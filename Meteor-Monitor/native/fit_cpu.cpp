// SPDX-License-Identifier: MIT
// fit_cpu.cpp — vectorised-free but cache-friendly batch LM fitting, one thread per star.
//
// Same model and same acceptance rules as starfind.py's scipy path, but the derivatives
// are analytic and the 7x7 normal equations are solved in-thread (Cholesky), so there is
// no Python-level call per star.
#include "common.h"

#include <algorithm>
#include <cmath>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#define FWHM_PER_SIGMA 2.354820045
static const double PI_ = 3.14159265358979323846;

// ---------------------------------------------------------------- 7x7 linear solve
// Cholesky on a symmetric positive definite 7x7. Written out because pulling in Eigen
// for one 7x7 solve is not worth the dependency.
static bool solve7(double A[7][7], double b[7], double out[7]) {
    double L[7][7] = {{0}};
    for (int i = 0; i < 7; i++) {
        for (int j = 0; j <= i; j++) {
            double s = A[i][j];
            for (int k = 0; k < j; k++) s -= L[i][k] * L[j][k];
            if (i == j) {
                if (s <= 0.0) return false;
                L[i][i] = std::sqrt(s);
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

// -------------------------------------------------------------- model and Jacobian
static inline void model_jac(const double p[7], const float* X, const float* Y, int K,
                             double* f, double* J) {
    const double B = p[0], A = p[1], dx = p[2], dy = p[3];
    const double sx = p[4], sy = p[5], th = p[6];
    const double c = std::cos(th), s = std::sin(th);
    const double isx2 = 1.0 / (sx * sx), isy2 = 1.0 / (sy * sy);
    for (int k = 0; k < K; k++) {
        const double ux = X[k] - dx, uy = Y[k] - dy;
        const double u = ux * c + uy * s;
        const double v = -ux * s + uy * c;
        const double q = u * u * isx2 + v * v * isy2;
        const double e = std::exp(-0.5 * q);
        const double Ae = A * e;
        f[k] = B + Ae;
        double* Jk = J + 7 * k;
        Jk[0] = 1.0;
        Jk[1] = e;
        Jk[2] = Ae * (u * c * isx2 - v * s * isy2);
        Jk[3] = Ae * (u * s * isx2 + v * c * isy2);
        Jk[4] = Ae * (u * u * isx2 / sx);
        Jk[5] = Ae * (v * v * isy2 / sy);
        Jk[6] = -Ae * u * v * (isx2 - isy2);
    }
}

static inline double cost_of(const double p[7], const float* X, const float* Y,
                             const float* val, const unsigned char* use, int K,
                             double* f, double* J) {
    model_jac(p, X, Y, K, f, J);
    double s = 0.0;
    for (int k = 0; k < K; k++) {
        if (!use[k]) continue;
        double d = f[k] - val[k];
        s += d * d;
    }
    return s;
}

// ----------------------------------------------------------------------- one star
static FitResult fit_one(const float* img, int H, int W, const Cand& c, int R, float sat,
                         int iters) {
    FitResult bad;
    bad.ok = false;
    bad.A = 0.f;
    bad.r = 0.f;
    bad.ratio = 0.f;
    bad.s_est = c.s_est;

    const int P = 2 * R + 1;
    const int K = P * P;
    if (K > 20000) return bad;

    static thread_local std::vector<float> X, Y, val;
    static thread_local std::vector<unsigned char> use;
    static thread_local std::vector<double> fbuf, jbuf;
    fbuf.resize(K);
    jbuf.resize((size_t)K * 7);
    X.resize(K);
    Y.resize(K);
    val.resize(K);
    use.resize(K);

    const int cx = (int)std::lround(c.x), cy = (int)std::lround(c.y);
    if (cx - R < 0 || cy - R < 0 || cx + R >= W || cy + R >= H) return bad;

    int ki = 0;
    for (int j = -R; j <= R; j++) {
        const float* row = img + (size_t)(cy + j) * W + (cx - R);
        for (int i = -R; i <= R; i++, ki++) {
            X[ki] = (float)i;
            Y[ki] = (float)j;
            val[ki] = row[i + R];
            // circular support, as in the Python fit: the square corners carry only
            // background and would inflate the rmse that crit 3 tests
            const bool in_circle = (i * i + j * j) <= (R + 0.5) * (R + 0.5);
            use[ki] = in_circle && ((sat > 0.f) ? (val[ki] < sat) : true);
        }
    }

    // initial guesses, as in the Python port
    std::vector<float> tmp(val);
    const int idx10 = std::max(0, (int)(0.10 * K));
    std::nth_element(tmp.begin(), tmp.begin() + idx10, tmp.end());
    const double B0 = tmp[idx10];
    double mx = val[0];
    for (int k = 1; k < K; k++) mx = std::max(mx, (double)val[k]);
    const double A0 = std::max(mx - B0, 1e-3);
    // moment initialisation, exactly as the scipy path does. Seeding sx from the
    // candidate half width instead converges to a collapsed solution on crowded stars
    // (A correct, fwhm 1.0, rmse huge) — 20 of Siril's 382 stars failed that way.
    double wsum = 0.0, sxx = 0.0, syy = 0.0;
    for (int k = 0; k < K; k++) {
        const double w = std::max((double)val[k] - B0, 0.0);
        wsum += w;
        sxx += w * X[k] * X[k];
        syy += w * Y[k] * Y[k];
    }
    if (wsum <= 0.0) return bad;
    const double sx0 = std::min(std::max(std::sqrt(std::max(sxx / wsum, 0.09)), 0.5), (double)R);
    const double sy0 = std::min(std::max(std::sqrt(std::max(syy / wsum, 0.09)), 0.5), (double)R);

    double p[7] = {B0, A0, 0.0, 0.0, sx0, sy0, 0.0};
    double* f = fbuf.data();
    double* J = jbuf.data();
    double cost = cost_of(p, X.data(), Y.data(), val.data(), use.data(), K, f, J);
    double lam = 1e-3;

    for (int it = 0; it < iters; it++) {
        model_jac(p, X.data(), Y.data(), K, f, J);
        double JtJ[7][7] = {{0}}, Jtr[7] = {0};
        for (int k = 0; k < K; k++) {
            if (!use[k]) continue;
            const double r = f[k] - val[k];
            const double* Jk = J + 7 * k;
            for (int a = 0; a < 7; a++) {
                Jtr[a] += Jk[a] * r;
                for (int b = a; b < 7; b++) JtJ[a][b] += Jk[a] * Jk[b];
            }
        }
        for (int a = 0; a < 7; a++)
            for (int b = 0; b < a; b++) JtJ[a][b] = JtJ[b][a];

        double A7[7][7], b7[7], dp[7];
        for (int a = 0; a < 7; a++) {
            for (int b = 0; b < 7; b++)
                A7[a][b] = JtJ[a][b] + (a == b ? lam * JtJ[a][a] + 1e-9 : 0.0);
            b7[a] = -Jtr[a];
        }
        if (!solve7(A7, b7, dp)) return bad;

        double pn[7];
        for (int a = 0; a < 7; a++) pn[a] = p[a] + dp[a];
        pn[4] = std::min(std::max(pn[4], 0.3), 2.0 * R);
        pn[5] = std::min(std::max(pn[5], 0.3), 2.0 * R);
        pn[2] = std::min(std::max(pn[2], -2.0), 2.0);
        pn[3] = std::min(std::max(pn[3], -2.0), 2.0);

        const double cn = cost_of(pn, X.data(), Y.data(), val.data(), use.data(), K, f, J);
        if (cn < cost) {
            for (int a = 0; a < 7; a++) p[a] = pn[a];
            cost = cn;
            lam = std::max(lam * 0.3, 1e-7);
        } else {
            lam = std::min(lam * 10.0, 1e7);
        }
    }

    if (!std::isfinite(p[1]) || p[1] <= 0.0) return bad;

    int used = 0;
    for (int k = 0; k < K; k++) used += use[k] ? 1 : 0;
    const double rmse = std::sqrt(cost / std::max(used, 1));

    const double sxa = std::fabs(p[4]), sya = std::fabs(p[5]);
    const double maj = std::max(sxa, sya), mnr = std::min(sxa, sya);
    FitResult r;
    r.ok = true;
    r.B = (float)p[0];
    r.A = (float)p[1];
    r.x = (float)(c.x + p[2]);
    r.y = (float)(c.y + p[3]);
    r.fwhm_maj = (float)(FWHM_PER_SIGMA * maj);
    r.fwhm_min = (float)(FWHM_PER_SIGMA * mnr);
    r.ratio = (float)(maj / std::max(mnr, 1e-6));
    double ang = std::fmod(std::atan2(std::sin(p[6]), std::cos(p[6])) * 180.0 / PI_, 180.0);
    if (ang < 0) ang += 180.0;
    if (sya > sxa) ang = std::fmod(ang + 90.0, 180.0);
    r.angle = (float)ang;
    r.rmse = (float)rmse;
    r.r = (float)(mnr / std::max(maj, 1e-6));
    r.s_est = c.s_est;
    return r;
}

std::vector<FitResult> fit_batch_cpu(const float* img, int H, int W,
                                     const std::vector<Cand>& cand,
                                     int radius, float sat, int iters) {
    std::vector<FitResult> out(cand.size());
#pragma omp parallel for schedule(dynamic, 16)
    for (int i = 0; i < (int)cand.size(); i++)
        out[i] = fit_one(img, H, W, cand[i], radius, sat, iters);
    return out;
}
