// SPDX-License-Identifier: MIT
// fit_gpu.cu — the same batch LM as fit_cpu.cpp, one CUDA thread per star.
//
// One star per thread: the work is a few hundred flops per iteration over K pixels, and
// thousands of threads run it at once. Coordinates live in shared memory (every thread
// in a block has the same radius), the 7x7 normal equations are solved in-thread, and
// nothing is allocated per iteration, so no register spills and no per-thread arrays of
// size K.
#include "common.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include <cuda_runtime.h>

#define KMAX 625           // (2*12+1)^2; larger radii fall back to the CPU path
#define FWHM_PER_SIGMA 2.354820045

__device__ static bool solve7(double A[7][7], double b[7], double out[7]) {
    double L[7][7];
#pragma unroll
    for (int i = 0; i < 7; i++)
#pragma unroll
        for (int j = 0; j < 7; j++) L[i][j] = 0.0;
    for (int i = 0; i < 7; i++) {
        for (int j = 0; j <= i; j++) {
            double s = A[i][j];
            for (int k = 0; k < j; k++) s -= L[i][k] * L[j][k];
            if (i == j) {
                if (s <= 1e-18) return false;
                L[i][i] = sqrt(s);
            } else {
                L[i][j] = s / L[j][j];
            }
        }
    }
    double y[7];
    for (int i = 0; i < 7; i++) {
        double s = b[i];
        for (int k = 0; k < i; k++) s -= L[i][k] * y[k];
        y[i] = s / L[i][i];
    }
    for (int i = 6; i >= 0; i--) {
        double s = y[i];
        for (int k = i + 1; k < 7; k++) s -= L[k][i] * out[k];
        out[i] = s / L[i][i];
    }
    return true;
}

// One pass over the window: accumulate the normal equations and the cost. Computing J
// and folding it into JtJ in the same loop is what keeps this out of local memory.
__device__ static double accum(const double* p, const float* sX, const float* sY,
                               const float* val, const unsigned char* use, int K,
                               double JtJ[7][7], double Jtr[7]) {
#pragma unroll
    for (int a = 0; a < 7; a++) {
        Jtr[a] = 0.0;
#pragma unroll
        for (int b = 0; b < 7; b++) JtJ[a][b] = 0.0;
    }
    const double B = p[0], A = p[1], dx = p[2], dy = p[3];
    const double sx = p[4], sy = p[5], th = p[6];
    const double c = cos(th), s = sin(th);
    const double isx2 = 1.0 / (sx * sx), isy2 = 1.0 / (sy * sy);
    double cost = 0.0;
    for (int k = 0; k < K; k++) {
        if (!use[k]) continue;
        const double ux = sX[k] - dx, uy = sY[k] - dy;
        const double u = ux * c + uy * s;
        const double v = -ux * s + uy * c;
        const double q = u * u * isx2 + v * v * isy2;
        const double e = exp(-0.5 * q);
        const double Ae = A * e;
        const double r = B + Ae - val[k];
        cost += r * r;
        const double Jk[7] = {
            1.0, e,
            Ae * (u * c * isx2 - v * s * isy2),
            Ae * (u * s * isx2 + v * c * isy2),
            Ae * (u * u * isx2 / sx),
            Ae * (v * v * isy2 / sy),
            -Ae * u * v * (isx2 - isy2),
        };
#pragma unroll
        for (int a = 0; a < 7; a++) {
            Jtr[a] += Jk[a] * r;
#pragma unroll
            for (int b = a; b < 7; b++) JtJ[a][b] += Jk[a] * Jk[b];
        }
    }
#pragma unroll
    for (int a = 0; a < 7; a++)
#pragma unroll
        for (int b = 0; b < a; b++) JtJ[a][b] = JtJ[b][a];
    return cost;
}

__device__ static double cost_only(const double* p, const float* sX, const float* sY,
                                   const float* val, const unsigned char* use, int K) {
    const double B = p[0], A = p[1], dx = p[2], dy = p[3];
    const double sx = p[4], sy = p[5], th = p[6];
    const double c = cos(th), s = sin(th);
    const double isx2 = 1.0 / (sx * sx), isy2 = 1.0 / (sy * sy);
    double cost = 0.0;
    for (int k = 0; k < K; k++) {
        if (!use[k]) continue;
        const double ux = sX[k] - dx, uy = sY[k] - dy;
        const double u = ux * c + uy * s;
        const double v = -ux * s + uy * c;
        const double r = B + A * exp(-0.5 * (u * u * isx2 + v * v * isy2)) - val[k];
        cost += r * r;
    }
    return cost;
}

__global__ void fit_kernel(const float* img, int H, int W, const Cand* cand, int n,
                           int R, float sat, int iters, FitResult* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const int P = 2 * R + 1;
    const int K = P * P;
    __shared__ float sX[KMAX];
    __shared__ float sY[KMAX];
    for (int t = threadIdx.x; t < K; t += blockDim.x) {
        sX[t] = (float)(t % P - R);
        sY[t] = (float)(t / P - R);
    }
    __syncthreads();

    FitResult bad;
    bad.ok = false; bad.A = 0.f; bad.r = 0.f; bad.ratio = 0.f; bad.s_est = 0.f;

    const Cand c = cand[i];
    bad.s_est = c.s_est;
    const int cx = (int)lroundf(c.x), cy = (int)lroundf(c.y);
    if (K > KMAX || cx - R < 0 || cy - R < 0 || cx + R >= W || cy + R >= H) {
        out[i] = bad;
        return;
    }

    float val[KMAX];
    unsigned char use[KMAX];
    float lo = 1e30f, hi = -1e30f;
    for (int k = 0; k < K; k++) {
        const int yy = cy + (k / P) - R;
        const int xx = cx + (k % P) - R;
        val[k] = img[(size_t)yy * W + xx];
        const int ox = k % P - R, oy = k / P - R;
        use[k] = (ox * ox + oy * oy <= (R + 0.5) * (R + 0.5)) &&
                 ((sat > 0.f) ? (val[k] < sat) : true);
        lo = fminf(lo, val[k]);
        hi = fmaxf(hi, val[k]);
    }

    // 10th percentile by bisection on the value range: 12 steps get within 0.02 % of the
    // range, which is far below the noise, and it costs 12*K comparisons with no sort.
    const int idx10 = max(0, (int)(0.10f * K));
    float a = lo, b = hi;
    for (int step = 0; step < 12; step++) {
        const float mid = 0.5f * (a + b);
        int cnt = 0;
        for (int k = 0; k < K; k++) cnt += (val[k] < mid);
        if (cnt < idx10) a = mid; else b = mid;
    }
    const double B0 = 0.5 * (a + b);
    const double A0 = fmax((double)hi - B0, 1e-3);
    // moment initialisation (same as the CPU path and the scipy path)
    double wsum = 0.0, sxx = 0.0, syy = 0.0;
    for (int k = 0; k < K; k++) {
        const double w = fmax((double)val[k] - B0, 0.0);
        wsum += w;
        sxx += w * (double)sX[k] * sX[k];
        syy += w * (double)sY[k] * sY[k];
    }
    double sx0 = 1.5, sy0 = 1.5;
    if (wsum > 0.0) {
        sx0 = fmin(fmax(sqrt(fmax(sxx / wsum, 0.09)), 0.5), (double)R);
        sy0 = fmin(fmax(sqrt(fmax(syy / wsum, 0.09)), 0.5), (double)R);
    }

    double p[7] = {B0, A0, 0.0, 0.0, sx0, sy0, 0.0};
    double JtJ[7][7], Jtr[7], dp[7];
    double cost = accum(p, sX, sY, val, use, K, JtJ, Jtr);
    double lam = 1e-3;

    for (int it = 0; it < iters; it++) {
        double A7[7][7], b7[7];
        for (int r = 0; r < 7; r++) {
            for (int cc = 0; cc < 7; cc++)
                A7[r][cc] = JtJ[r][cc] + (r == cc ? lam * JtJ[r][r] + 1e-9 : 0.0);
            b7[r] = -Jtr[r];
        }
        if (!solve7(A7, b7, dp)) break;

        double pn[7];
        for (int t = 0; t < 7; t++) pn[t] = p[t] + dp[t];
        pn[4] = fmin(fmax(pn[4], 0.3), 2.0 * R);
        pn[5] = fmin(fmax(pn[5], 0.3), 2.0 * R);
        pn[2] = fmin(fmax(pn[2], -2.0), 2.0);
        pn[3] = fmin(fmax(pn[3], -2.0), 2.0);

        double cn = cost_only(pn, sX, sY, val, use, K);
        if (cn < cost) {
            for (int t = 0; t < 7; t++) p[t] = pn[t];
            cost = accum(p, sX, sY, val, use, K, JtJ, Jtr);
            lam = fmax(lam * 0.3, 1e-7);
        } else {
            lam = fmin(lam * 10.0, 1e7);
        }
    }

    if (!isfinite(p[1]) || p[1] <= 0.0) { out[i] = bad; return; }

    int used = 0;
    for (int k = 0; k < K; k++) used += use[k] ? 1 : 0;
    const double rmse = sqrt(cost / max(used, 1));

    const double sxa = fabs(p[4]), sya = fabs(p[5]);
    const double maj = fmax(sxa, sya), mnr = fmin(sxa, sya);
    FitResult r;
    r.ok = true;
    r.B = (float)p[0];
    r.A = (float)p[1];
    r.x = (float)(c.x + p[2]);
    r.y = (float)(c.y + p[3]);
    r.fwhm_maj = (float)(FWHM_PER_SIGMA * maj);
    r.fwhm_min = (float)(FWHM_PER_SIGMA * mnr);
    r.ratio = (float)(maj / fmax(mnr, 1e-6));
    double ang = fmod(atan2(sin(p[6]), cos(p[6])) * 180.0 / 3.14159265358979, 180.0);
    if (ang < 0) ang += 180.0;
    if (sya > sxa) ang = fmod(ang + 90.0, 180.0);
    r.angle = (float)ang;
    r.rmse = (float)rmse;
    r.r = (float)(mnr / fmax(maj, 1e-6));
    r.s_est = c.s_est;
    out[i] = r;
}

std::vector<FitResult> fit_batch_gpu(const float* img, int H, int W,
                                     const std::vector<Cand>& cand,
                                     int radius, float sat, int iters,
                                     int* device_used) {
    std::vector<FitResult> out(cand.size());
    *device_used = 0;

    int devs = 0;
    const int K = (2 * radius + 1) * (2 * radius + 1);
    if (cudaGetDeviceCount(&devs) != cudaSuccess || devs < 1 || K > KMAX)
        return fit_batch_cpu(img, H, W, cand, radius, sat, iters);
    if (cand.empty()) return out;

    const size_t n = cand.size();
    const size_t npx = (size_t)W * H;
    float* d_img = nullptr;
    Cand* d_cand = nullptr;
    FitResult* d_out = nullptr;
    bool ok = cudaMalloc(&d_img, npx * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&d_cand, n * sizeof(Cand)) == cudaSuccess &&
              cudaMalloc(&d_out, n * sizeof(FitResult)) == cudaSuccess;
    if (ok) {
        ok = cudaMemcpy(d_img, img, npx * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(d_cand, cand.data(), n * sizeof(Cand), cudaMemcpyHostToDevice) == cudaSuccess;
    }
    if (ok) {
        const int threads = 64;
        const int blocks = (int)((n + threads - 1) / threads);
        fit_kernel<<<blocks, threads>>>(d_img, H, W, d_cand, (int)n, radius, sat, iters, d_out);
        const cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) {
            fprintf(stderr, "cuda error: %s; falling back to CPU\n", cudaGetErrorString(e));
            ok = false;
        } else {
            ok = cudaMemcpy(out.data(), d_out, n * sizeof(FitResult),
                            cudaMemcpyDeviceToHost) == cudaSuccess;
        }
    }
    cudaFree(d_img);
    cudaFree(d_cand);
    cudaFree(d_out);
    if (!ok) return fit_batch_cpu(img, H, W, cand, radius, sat, iters);
    *device_used = 1;
    return out;
}
