// SPDX-License-Identifier: MIT
// common.h — shared types between the CPU and CUDA PSF fitters.
#pragma once
#include <vector>

struct Cand {
    float x, y;        // candidate centre, image pixels
    float s_est;       // half width at half maximum from the candidate check
};

struct FitResult {
    float B, A;        // local background and amplitude
    float x, y;        // fitted centre
    float fwhm_maj, fwhm_min;
    float ratio;       // major / minor
    float angle;       // degrees, major axis, [0,180)
    float rmse;
    float r;           // minor / major, the quantity reject_star() tests
    float s_est;       // returned so the caller can apply crit 2
    bool ok;
};

// Fits every candidate. Both back ends run the same Levenberg-Marquardt on the same
// elliptical Gaussian; only the execution unit differs (OpenMP thread vs CUDA thread).
std::vector<FitResult> fit_batch_cpu(const float* img, int H, int W,
                                     const std::vector<Cand>& cand,
                                     int radius, float sat, int iters);

std::vector<FitResult> fit_batch_gpu(const float* img, int H, int W,
                                     const std::vector<Cand>& cand,
                                     int radius, float sat, int iters,
                                     int* device_used);
