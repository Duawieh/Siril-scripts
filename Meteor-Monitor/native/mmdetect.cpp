// SPDX-License-Identifier: MIT
// mmdetect.cpp — native star finder, Python-callable.
//
// This is the same pipeline as starfind.py, compiled:
//
//   FITS -> (CFA green interpolation) -> FnNoise1 -> gaussian sigma=2 -> threshold
//        -> whole-box maxima -> four-direction quality check -> batch LM PSF fit
//        -> reject_star criteria -> CSV
//
// The only thing Python still does is drive it: starfind.py runs this exe with a few
// flags and parses the CSV. GPU is optional (--gpu) and falls back to the CPU path.
//
//   mmdetect.exe --image frame.fit --radius 5 --roundness 0.5 --csv out.csv
#include "common.h"

// stb_image decodes JPEG/PNG/TIFF/BMP so this exe is not limited to FITS. Single
// header, public domain, no build dependency.
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_HDR
#define STBI_NO_PIC
#define STBI_NO_PNM
#include "stb_image.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

static const double FWHM_PER_SIGMA = 2.354820045;
static const double PI = 3.14159265358979323846;

// ----------------------------------------------------------------------- FITS
struct Fits {
    int W = 0, H = 0;
    std::vector<float> px;
    std::string bayer, roworder;
    int bitpix = 0;
    bool ok = false;
    const char* kind = "fits";
};

// FITS is big-endian; x86 is little-endian, so every element needs a byte swap.
static inline uint16_t bswap16(uint16_t v) { return (uint16_t)((v >> 8) | (v << 8)); }
static inline uint32_t bswap32(uint32_t v) {
    return (v >> 24) | ((v >> 8) & 0x0000FF00u) | ((v << 8) & 0x00FF0000u) | (v << 24);
}
static inline uint64_t bswap64(uint64_t v) {
    return ((uint64_t)bswap32((uint32_t)v) << 32) | bswap32((uint32_t)(v >> 32));
}

static std::string trim(const std::string& s) {
    size_t a = s.find_first_not_of(" \t'");
    size_t b = s.find_last_not_of(" \t'");
    return (a == std::string::npos) ? "" : s.substr(a, b - a + 1);
}

static bool read_fits(const char* path, Fits& f, std::string& err) {
    FILE* fp = fopen(path, "rb");
    if (!fp) { err = "cannot open file"; return false; }

    char card[81];
    long data_start = 0;
    int bitpix = 0, naxis = 0, W = 0, H = 0, depth = 1;
    double bzero = 0.0, bscale = 1.0;
    std::string bayer, roworder;

    for (int i = 0; i < 64; i++) {
        if (fread(card, 1, 80, fp) != 80) break;
        card[80] = 0;
        data_start += 80;
        std::string key(card, 8);
        key = trim(key);
        if (key == "END") break;
        if (card[8] != '=') continue;
        std::string raw(card + 10);
        size_t slash = raw.find('/');
        std::string val = trim(slash == std::string::npos ? raw : raw.substr(0, slash));
        if (key == "BITPIX") bitpix = atoi(val.c_str());
        else if (key == "NAXIS") naxis = atoi(val.c_str());
        else if (key == "NAXIS1") W = atoi(val.c_str());
        else if (key == "NAXIS2") H = atoi(val.c_str());
        else if (key == "NAXIS3") depth = atoi(val.c_str());
        else if (key == "BZERO") bzero = atof(val.c_str());
        else if (key == "BSCALE") bscale = atof(val.c_str());
        else if (key == "BAYERPAT") bayer = val;
        else if (key == "ROWORDER") roworder = val;
    }
    data_start = ((data_start + 2879) / 2880) * 2880;
    if (getenv("MMD_DEBUG"))
        fprintf(stderr, "dbg: bitpix=%d %dx%dx%d bzero=%g bscale=%g bayer=%s roworder=%s data_start=%ld\n",
                bitpix, W, H, depth, bzero, bscale, bayer.c_str(), roworder.c_str(), data_start);

    if (bitpix == 0 || W <= 0 || H <= 0 || naxis < 2) {
        err = "not a FITS image (missing BITPIX/NAXIS)";
        fclose(fp);
        return false;
    }

    const size_t npx = (size_t)W * H * (depth > 0 ? depth : 1);
    std::vector<float> buf(npx);
    fseek(fp, data_start, SEEK_SET);

    if (bitpix == 16) {
        // FITS stores 16-bit data as SIGNED int16; unsigned files put the offset in
        // BZERO (32768). Reading it as uint16 shifts everything by 65536.
        std::vector<int16_t> raw(npx);
        size_t got = fread(raw.data(), 2, npx, fp);
        if (got != npx) { err = "short read"; fclose(fp); return false; }
        for (size_t i = 0; i < npx; i++)
            buf[i] = (float)((double)(int16_t)bswap16((uint16_t)raw[i]) + bzero) * (float)bscale;
    } else if (bitpix == 8) {
        std::vector<uint8_t> raw(npx);
        if (fread(raw.data(), 1, npx, fp) != npx) { err = "short read"; fclose(fp); return false; }
        for (size_t i = 0; i < npx; i++)
            buf[i] = (float)((double)(int16_t)bswap16((uint16_t)raw[i]) + bzero) * (float)bscale;
    } else if (bitpix == 32) {
        std::vector<int32_t> raw(npx);
        if (fread(raw.data(), 4, npx, fp) != npx) { err = "short read"; fclose(fp); return false; }
        for (size_t i = 0; i < npx; i++)
            buf[i] = (float)((double)(int16_t)bswap16((uint16_t)raw[i]) + bzero) * (float)bscale;
    } else if (bitpix == -32) {
        if (fread(buf.data(), 4, npx, fp) != npx) { err = "short read"; fclose(fp); return false; }
        if (bscale != 1.0 || bzero != 0.0)
            for (size_t i = 0; i < npx; i++) buf[i] = (float)(buf[i] * bscale + bzero);
    } else if (bitpix == -64) {
        std::vector<double> raw(npx);
        if (fread(raw.data(), 8, npx, fp) != npx) { err = "short read"; fclose(fp); return false; }
        for (size_t i = 0; i < npx; i++) buf[i] = (float)(raw[i] * bscale + bzero);
    } else {
        err = "unsupported BITPIX";
        fclose(fp);
        return false;
    }
    fclose(fp);

    // FITS stores the first axis fastest: reshape (depth, H, W) then average the planes.
    std::vector<float> out((size_t)W * H);
    for (size_t i = 0; i < out.size(); i++) {
        float s = 0.f;
        for (int d = 0; d < (depth > 0 ? depth : 1); d++) s += buf[(size_t)d * out.size() + i];
        out[i] = s / (float)(depth > 0 ? depth : 1);
    }
    if (getenv("MMD_DEBUG"))
        fprintf(stderr, "dbg: px[0..3]= %g %g %g %g\n", out[0], out[1], out[2], out[3]);
    f.W = W; f.H = H; f.px.swap(out);
    f.bayer = bayer; f.roworder = roworder; f.bitpix = bitpix;
    f.ok = true;
    return true;
}

// ------------------------------------------------------------------ raster input
// Anything stb_image can decode. 16-bit PNG/TIFF stays 16-bit; 8-bit JPEG becomes
// 8-bit, which is a lossy input for a noise model but is what the user has.
static bool read_image_stb(const char* path, Fits& f, std::string& err) {
    int w = 0, h = 0, n = 0;
    const bool wide = stbi_is_16_bit(path) != 0;
    std::vector<float> buf;
    if (wide) {
        unsigned short* d = stbi_load_16(path, &w, &h, &n, 0);
        if (!d) { err = stbi_failure_reason(); return false; }
        const size_t npx = (size_t)w * h * n;
        buf.resize(npx);
        for (size_t i = 0; i < npx; i++) buf[i] = (float)d[i];
        stbi_image_free(d);
    } else {
        unsigned char* d = stbi_load(path, &w, &h, &n, 0);
        if (!d) { err = stbi_failure_reason(); return false; }
        const size_t npx = (size_t)w * h * n;
        buf.resize(npx);
        for (size_t i = 0; i < npx; i++) buf[i] = (float)d[i];
        stbi_image_free(d);
    }
    if (w <= 0 || h <= 0) { err = "empty image"; return false; }
    std::vector<float> out((size_t)w * h);
    const int planes = (n >= 3) ? 3 : 1;
    for (size_t i = 0; i < out.size(); i++) {
        float s = 0.f;
        for (int c = 0; c < planes; c++) s += buf[i * n + c];
        out[i] = s / (float)planes;
    }
    f.W = w; f.H = h; f.px.swap(out);
    f.bayer.clear(); f.roworder.clear();
    f.bitpix = wide ? 16 : 8;
    f.ok = true;
    f.kind = wide ? "image16" : "image8";
    return true;
}

// -------------------------------------------------------------------- statistics
static float median_of(std::vector<float>& v) {
    if (v.empty()) return 0.f;
    size_t n = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + n, v.end());
    return v[n];
}

// FnNoise1_float(): per-row sigma of first differences with 3-sigma clipping, median
// over rows, times 1/sqrt(2).
static float fn_noise1(const float* img, int H, int W) {
    std::vector<float> rowsig;
    rowsig.reserve(H);
    std::vector<float> d;
    d.reserve(W);
    for (int y = 0; y < H; y++) {
        const float* row = img + (size_t)y * W;
        d.resize(W - 1);
        for (int x = 0; x + 1 < W; x++) d[x] = row[x + 1] - row[x];
        std::vector<unsigned char> keep(d.size(), 1);
        float sd = 0.f;
        for (int it = 0; it < 3; it++) {
            double sum = 0.0, sum2 = 0.0;
            size_t n = 0;
            for (size_t i = 0; i < d.size(); i++)
                if (keep[i]) { sum += d[i]; sum2 += (double)d[i] * d[i]; n++; }
            if (n < 2) break;
            const double m = sum / n;
            const double var = std::max(sum2 / n - m * m, 1e-12);
            sd = (float)std::sqrt(var);
            bool changed = false;
            for (size_t i = 0; i < d.size(); i++) {
                const bool k = std::fabs(d[i] - m) < 3.0 * sd;
                if (k != (bool)keep[i]) { keep[i] = k; changed = true; }
            }
            if (!changed) break;
        }
        rowsig.push_back(sd);
    }
    return median_of(rowsig) * 0.70710678f;
}

// ------------------------------------------------------------------ basics on 2-D
// OpenCV's default border for GaussianBlur is BORDER_REFLECT_101; reproduce it so the
// numbers match the Python pipeline.
static inline int reflect101(int i, int n) {
    if (n == 1) return 0;
    while (i < 0 || i >= n) {
        if (i < 0) i = -i;
        if (i >= n) i = 2 * (n - 1) - i;
    }
    return i;
}

static void gaussian_blur(const std::vector<float>& in, std::vector<float>& out,
                          int H, int W, double sigma) {
    // OpenCV picks ksize = round(sigma * 4 * 2 + 1) | 1 for float images, i.e. 17 taps
    // at sigma = 2. Matching it matters: a 13-tap truncation shifts the smoothed values
    // enough to move borderline candidates in and out of the quality checks.
    const int r = (int)std::lround(4.0 * sigma);
    std::vector<float> k(2 * r + 1);
    double sum = 0.0;
    for (int i = -r; i <= r; i++) {
        const double v = std::exp(-0.5 * i * i / (sigma * sigma));
        k[i + r] = (float)v;
        sum += v;
    }
    for (auto& v : k) v = (float)(v / sum);

    std::vector<float> tmp((size_t)H * W);
#pragma omp parallel for schedule(static)
    for (int y = 0; y < H; y++) {
        const float* src = in.data() + (size_t)y * W;
        float* dst = tmp.data() + (size_t)y * W;
        for (int x = 0; x < W; x++) {
            double s = 0.0;
            for (int i = -r; i <= r; i++) s += k[i + r] * src[reflect101(x + i, W)];
            dst[x] = (float)s;
        }
    }
    out.resize((size_t)H * W);
#pragma omp parallel for schedule(static)
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            double s = 0.0;
            for (int i = -r; i <= r; i++)
                s += k[i + r] * tmp[(size_t)reflect101(y + i, H) * W + x];
            out[(size_t)y * W + x] = (float)s;
        }
    }
}

// separable max filter, radius r
static void box_max(const std::vector<float>& in, std::vector<float>& out,
                    int H, int W, int r) {
    std::vector<float> tmp((size_t)H * W);
#pragma omp parallel for schedule(static)
    for (int y = 0; y < H; y++) {
        const float* src = in.data() + (size_t)y * W;
        float* dst = tmp.data() + (size_t)y * W;
        for (int x = 0; x < W; x++) {
            const int a = std::max(0, x - r), b = std::min(W - 1, x + r);
            float m = src[a];
            for (int i = a + 1; i <= b; i++) m = std::max(m, src[i]);
            dst[x] = m;
        }
    }
    out.resize((size_t)H * W);
#pragma omp parallel for schedule(static)
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            const int a = std::max(0, y - r), b = std::min(H - 1, y + r);
            float m = tmp[(size_t)a * W + x];
            for (int i = a + 1; i <= b; i++) m = std::max(m, tmp[(size_t)i * W + x]);
            out[(size_t)y * W + x] = m;
        }
    }
}

// ------------------------------------------------------------------ CFA handling
// interpolate_nongreen(): every non-green pixel becomes the weighted mean of its green
// neighbours, weights 1 for (dx+dy)==1 and 1/sqrt(2) otherwise — the original's quirk.
static void interpolate_nongreen(std::vector<float>& img, int H, int W,
                                 const std::string& bayer, const std::string& roworder) {
    bool green[2][2] = {{false, false}, {false, false}};
    std::string p = bayer;
    for (auto& c : p) c = (char)toupper((unsigned char)c);
    if (p == "RGGB" || p == "BGGR") { green[0][1] = true; green[1][0] = true; }
    else if (p == "GRBG" || p == "GBRG") { green[0][0] = true; green[1][1] = true; }
    else return;

    bool flip = false;
    std::string ro = roworder;
    for (auto& c : ro) c = (char)toupper((unsigned char)c);
    if (ro.rfind("BOTTOM", 0) == 0) flip = true;

    std::vector<float> out(img);
    const float wDiag = 0.70710678f;
#pragma omp parallel for schedule(static)
    for (int y = 0; y < H - 1; y++) {
        for (int x = 0; x < W - 1; x++) {
            const int ry = flip ? (1 - (y & 1)) : (y & 1);
            if (green[ry][x & 1]) continue;
            float acc = 0.f, wsum = 0.f;
            for (int dy = -1; dy <= 1; dy++) {
                for (int dx = -1; dx <= 1; dx++) {
                    if (!dx && !dy) continue;
                    const int nx = x + dx, ny = y + dy;
                    if (nx < 0 || ny < 0 || nx >= W || ny >= H) continue;
                    const int nry = flip ? (1 - (ny & 1)) : (ny & 1);
                    if (!green[nry][nx & 1]) continue;
                    const float w = ((dx + dy) == 1) ? 1.f : wDiag;
                    acc += w * img[(size_t)ny * W + nx];
                    wsum += w;
                }
            }
            if (wsum > 0.f) out[(size_t)y * W + x] = acc / wsum;
        }
    }
    img.swap(out);
}

// ------------------------------------------------------------- candidate checks
struct Check { bool keep; float s_est; };

static Check four_dir_check(const std::vector<float>& sm, int H, int W, int x, int y,
                            float bg, float thr_local, int limit) {
    const float peak = sm[(size_t)y * W + x];
    if (peak <= bg) return {false, 0.f};
    const float half = bg + 0.5f * (peak - bg);
    float w[4], a[4];
    static const int DX[4] = {-1, 1, 0, 0};
    static const int DY[4] = {0, 0, -1, 1};
    for (int d = 0; d < 4; d++) {
        int i = 1;
        while (i <= limit) {
            const int xx = x + DX[d] * i, yy = y + DY[d] * i;
            if (xx < 0 || yy < 0 || xx >= W || yy >= H) break;
            if (sm[(size_t)yy * W + xx] < half) break;
            i++;
        }
        const int xx = x + DX[d] * i, yy = y + DY[d] * i;
        const float edge = (xx >= 0 && yy >= 0 && xx < W && yy < H)
                               ? sm[(size_t)yy * W + xx] : bg;
        w[d] = (float)i;
        a[d] = (peak - edge) * (float)i;
    }
    const float ar = a[1], al = a[0], au = a[3], ad = a[2];
    const float sr = w[1], sl = w[0], su = w[3], sd = w[2];
    const float a_r = std::max(al, ar), a_c = std::max(au, ad);
    const float s_r = std::max(sl, sr), s_c = std::max(su, sd);
    if (std::min(a_r, a_c) <= 1e-6f || std::min(s_r, s_c) <= 1e-6f) return {false, 0.f};
    if (a_r / a_c > 2.0f || s_r / s_c > 2.0f) return {false, 0.f};
    if (std::max(a_r, a_c) < thr_local * (float)limit * 0.5f) return {false, 0.f};
    return {true, std::max(s_r, s_c)};
}

// ------------------------------------------------------------------------ main
static void usage() {
    printf("mmdetect — native star finder\n"
           "  mmdetect --image frame.fit [--radius 5] [--sigma 1.0] [--roundness 0.5]\n"
           "           [--max-r 1.0] [--gpu|--cpu] [--iters 30] [--cfa auto|on|off]\n"
           "           [--noise fn1|mad] [--csv out.csv] [--top 20]\n");
}

int main(int argc, char** argv) {
    std::string image, csv, dumpcand;
    int radius = 5, iters = 30, top = 0;
    float ksigma = 1.0f, roundness = 0.5f, max_r = 1.0f;
    bool gpu = false, cfa_force_on = false, cfa_force_off = false;
    bool noise_mad = false;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&](const char* def) -> const char* {
            return (i + 1 < argc) ? argv[++i] : def;
        };
        if (a == "--image") image = next("");
        else if (a == "--csv") csv = next("");
        else if (a == "--dump-cand") dumpcand = next("");
        else if (a == "--radius") radius = atoi(next("5"));
        else if (a == "--sigma") ksigma = (float)atof(next("1.0"));
        else if (a == "--roundness") roundness = (float)atof(next("0.5"));
        else if (a == "--max-r") max_r = (float)atof(next("1.0"));
        else if (a == "--iters") iters = atoi(next("30"));
        else if (a == "--top") top = atoi(next("0"));
        else if (a == "--gpu") gpu = true;
        else if (a == "--cpu") gpu = false;
        else if (a == "--cfa-on") cfa_force_on = true;
        else if (a == "--cfa-off") cfa_force_off = true;
        else if (a == "--noise" && std::string(next("fn1")) == "mad") noise_mad = true;
        else if (a == "-h" || a == "--help") { usage(); return 0; }
    }
    if (image.empty()) { usage(); return 2; }

    const auto t0 = std::chrono::steady_clock::now();
    Fits f;
    std::string err;
    if (!read_fits(image.c_str(), f, err)) {
        std::string err2;
        if (!read_image_stb(image.c_str(), f, err2)) {
            fprintf(stderr, "error: %s: not FITS (%s) and not a readable image (%s)\n",
                    image.c_str(), err.c_str(), err2.c_str());
            return 1;
        }
    }
    const int H = f.H, W = f.W;

    bool cfa = cfa_force_on || (!cfa_force_off && !f.bayer.empty());
    if (cfa) interpolate_nongreen(f.px, H, W, f.bayer, f.roworder);

    // noise and threshold
    float sig;
    if (noise_mad) {
        std::vector<float> tmp(f.px);
        const float med = median_of(tmp);
        for (auto& v : f.px) tmp.push_back(std::fabs(v - med));
        // recompute properly: MAD about the median
        std::vector<float> dev(f.px.size());
        for (size_t i = 0; i < f.px.size(); i++) dev[i] = std::fabs(f.px[i] - med);
        sig = 1.4826f * median_of(dev);
    } else {
        sig = fn_noise1(f.px.data(), H, W);
    }
    std::vector<float> tmpmed(f.px);
    const float med = median_of(tmpmed);
    const float thr = med + 5.0f * ksigma * sig;
    float maxv = f.px[0];
    for (float v : f.px) maxv = std::max(maxv, v);

    const auto t1 = std::chrono::steady_clock::now();

    // gaussian smoothing and whole-box maxima
    std::vector<float> sm;
    gaussian_blur(f.px, sm, H, W, 2.0);
    std::vector<float> mx;
    box_max(sm, mx, H, W, radius);

    std::vector<Cand> cand;
    const int edge = radius + 1;
    for (int y = edge; y < H - edge; y++) {
        for (int x = edge; x < W - edge; x++) {
            const size_t i = (size_t)y * W + x;
            if (sm[i] < thr) continue;
            if (sm[i] < mx[i]) continue;
            Check c = four_dir_check(sm, H, W, x, y, med, 5.0f * ksigma * sig, radius);
            if (!c.keep) continue;
            cand.push_back({(float)x, (float)y, c.s_est});
        }
    }
    if (!dumpcand.empty()) {
        FILE* fp = fopen(dumpcand.c_str(), "wb");
        if (fp) {
            fprintf(fp, "x,y,s_est\n");
            for (const auto& c : cand) fprintf(fp, "%.0f,%.0f,%.3f\n", c.x, c.y, c.s_est);
            fclose(fp);
        }
    }
    const auto t2 = std::chrono::steady_clock::now();

    const float sat = med + 0.7f * (maxv - med);
    std::vector<FitResult> fits;
    int device_used = 0;
    if (gpu) fits = fit_batch_gpu(f.px.data(), H, W, cand, radius, sat, iters, &device_used);
    else fits = fit_batch_cpu(f.px.data(), H, W, cand, radius, sat, iters);
    const auto t3 = std::chrono::steady_clock::now();

    // reject_star()
    std::vector<FitResult> kept;
    kept.reserve(fits.size());
    for (const auto& r : fits) {
        if (!r.ok) continue;
        if (r.r < roundness || r.r > max_r) continue;
        const bool saturated = r.A > (maxv - med) * 0.7f;
        if (!saturated && r.rmse * ksigma / std::max(r.A, 1e-9f) > 0.2f) continue;
        if (r.s_est > 0.f) {
            const double lim = r.s_est * FWHM_PER_SIGMA *
                               (1.0 + 0.5 * std::log(std::max((double)r.s_est, 1e-3) / 2.0));
            if (r.fwhm_maj > lim) continue;
        }
        kept.push_back(r);
    }
    // duplicate suppression on the fitted centres (same rule as the Python port)
    std::sort(kept.begin(), kept.end(),
              [](const FitResult& a, const FitResult& b) { return a.A > b.A; });
    std::vector<FitResult> stars;
    const float sep = std::max(2.0f, radius * 0.6f);
    for (const auto& r : kept) {
        bool dup = false;
        for (const auto& s : stars) {
            const float dx = r.x - s.x, dy = r.y - s.y;
            if (dx * dx + dy * dy < sep * sep) { dup = true; break; }
        }
        if (!dup) stars.push_back(r);
    }
    const auto t4 = std::chrono::steady_clock::now();

    auto ms = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    printf("image=%s\n", image.c_str());
    printf("shape=%dx%d\n", W, H);
    printf("kind=%s\n", f.kind);
    printf("cfa=%d\n", cfa ? 1 : 0);
    printf("noise=%.4f\n", sig);
    printf("median=%.4f\n", med);
    printf("threshold=%.4f\n", thr);
    printf("candidates=%d\n", (int)cand.size());
    printf("fitted=%d\n", (int)fits.size());
    printf("stars=%d\n", (int)stars.size());
    printf("device=%s\n", device_used ? "gpu" : "cpu");
    printf("ms_read=%.1f\n", ms(t0, t1));
    printf("ms_candidates=%.1f\n", ms(t1, t2));
    printf("ms_fit=%.1f\n", ms(t2, t3));
    printf("ms_reject=%.1f\n", ms(t3, t4));

    if (!csv.empty()) {
        FILE* fp = fopen(csv.c_str(), "wb");
        if (!fp) { fprintf(stderr, "cannot write %s\n", csv.c_str()); return 3; }
        fprintf(fp, "x,y,A,fwhm_maj,fwhm_min,ratio,angle,rmse,peak_snr\n");
        for (const auto& s : stars)
            fprintf(fp, "%.2f,%.2f,%.1f,%.3f,%.3f,%.3f,%.1f,%.2f,%.1f\n",
                    s.x, s.y, s.A, s.fwhm_maj, s.fwhm_min, s.ratio, s.angle, s.rmse,
                    s.A / std::max(sig, 1e-6f));
        fclose(fp);
        printf("csv=%s\n", csv.c_str());
    }
    if (top > 0) {
        printf("\n%8s %8s %8s %8s %8s %8s\n", "ratio", "maj", "min", "x", "y", "A/sig");
        for (int i = 0; i < (int)std::min((size_t)top, stars.size()); i++) {
            const auto& s = stars[i];
            printf("%8.2f %8.2f %8.2f %8.0f %8.0f %8.1f\n", s.ratio, s.fwhm_maj,
                   s.fwhm_min, s.x, s.y, s.A / std::max(sig, 1e-6f));
        }
    }
    return 0;
}
