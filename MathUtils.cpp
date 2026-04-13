// ============================================================
// File    : MathUtils.cpp
// Purpose : 1D signal processing for sub-pixel edge detection
// Deps    : Eigen3, OpenCV, C++17 standard library
// Rules   : No OLS | No GaussianBlur | No magic numbers |
//           No std::rand | No silent failures
// ============================================================

#include "MathUtils.h"
#include <iostream>
#include <numeric>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <opencv2/imgproc.hpp>

namespace MathUtils {

    std::vector<double> extractProfile(
        const cv::Mat& img,
        cv::Point      A,
        cv::Point      B
    ) {
        // ENTRY VALIDATION (throw)
        if (img.empty()) {
            throw std::invalid_argument("Image is empty");
        }
        if (img.type() != CV_8UC1) {
            throw std::invalid_argument("Requires CV_8UC1 grayscale image");
        }
        if (A == B) {
            throw std::invalid_argument("Zero-length ray from A to B");
        }

        // INTERNAL BOUNDS CLAMP (safety net)
        auto clamp_pt = [&](cv::Point p) {
            p.x = std::clamp(p.x, 0, img.cols - 1);
            p.y = std::clamp(p.y, 0, img.rows - 1);
            return p;
        };
        A = clamp_pt(A);
        B = clamp_pt(B);

        // SAMPLING
        cv::LineIterator it(img, A, B, 8);
        std::vector<double> profile;
        profile.reserve(it.count);

        for (int i = 0; i < it.count; ++i, ++it) {
            // Cast inline — NO uchar intermediate variables
            profile.push_back(static_cast<double>(img.at<uchar>(it.pos())));
        }

        // POST-CHECK (warn, don't throw)
        if (profile.size() < MIN_PROFILE_LEN) {
            std::cerr << "[WARN] Ray too short (" << profile.size() 
                      << " px) after clamping — skipping.\n";
            return {};
        }

        return profile;
    }

    std::vector<double> gaussianSmooth1D(
        const std::vector<double>& signal,
        const std::vector<double>& kernel
    ) {
        // KERNEL VALIDATION
        double kernelSum = std::accumulate(kernel.begin(), kernel.end(), 0.0);
        if (std::abs(kernelSum - 1.0) > EPSILON) {
            throw std::invalid_argument("Kernel not normalized (sum != 1.0)");
        }

        // SHORT SIGNAL
        if (signal.size() < kernel.size()) {
            std::cerr << "[WARN] Signal shorter than kernel — returning original.\n";
            return signal;
        }

        const int n = static_cast<int>(signal.size());
        const int m = static_cast<int>(kernel.size());
        const int half = m / 2;

        // Pre-allocate: zero-padded output
        std::vector<double> output(n, 0.0);

        // CONVOLUTION (replicate-padding at boundaries)
        for (int i = 0; i < n; ++i) {
            for (int k = 0; k < m; ++k) {
                int srcIdx = i + k - half;
                // Clamp index for replicate padding
                int clampIdx = std::clamp(srcIdx, 0, n - 1);
                output[i] += kernel[k] * signal[clampIdx];
            }
        }

        return output;
    }

    std::vector<double> computeGradient(const std::vector<double>& signal) {
        const int n = static_cast<int>(signal.size());
        if (n < 2) {
            return {};
        }

        std::vector<double> gradient(n, 0.0);

        // i=0: Forward difference
        gradient[0] = signal[1] - signal[0];

        // i=1..N-2: Central difference
        for (int i = 1; i < n - 1; ++i) {
            gradient[i] = (signal[i + 1] - signal[i - 1]) / 2.0;
        }

        // i=N-1: Backward difference
        gradient[n - 1] = signal[n - 1] - signal[n - 2];

        return gradient;
    }

    int findPeakGradientIndex(const std::vector<double>& gradient) {
        if (gradient.size() < 3) {
            return -1; // sentinel path
        }

        auto it = std::max_element(gradient.begin(), gradient.end(), 
            [](double a, double b) {
                return std::abs(a) < std::abs(b);
            });

        return static_cast<int>(std::distance(gradient.begin(), it));
    }

    SubPixelResult parabolicInterpolate(
        const std::vector<double>& gradient,
        int                        peakIndex
    ) {
        // STEP 1 — Boundary check
        const int n = static_cast<int>(gradient.size());
    if (peakIndex <= 0 || peakIndex >= n - 1) {
        return {0.0, false, 0.0, "Peak at boundary \u2014 no neighbors"};
    }

        // STEP 2 — Extract neighbors
        const double g_prev = gradient[peakIndex - 1];
        const double g0     = gradient[peakIndex];
        const double g_next = gradient[peakIndex + 1];

        // STEP 3 — Denominator guard (catches flat gradients)
        const double denom = 2.0 * (g_prev + g_next - 2.0 * g0);
        if (std::abs(denom) < EPSILON) {
            return {0.0, false, 0.0, "Flat gradient — denominator near zero"};
        }

        // STEP 4 — Compute delta
        const double delta = (g_prev - g_next) / denom;

        // STEP 5 — Validity check
        if (std::abs(delta) > DELTA_MAX) {
            return {static_cast<double>(peakIndex), false, delta, 
                    "Delta=" + std::to_string(delta) + " exceeds ±0.5"};
        }

        // STEP 6 — Success
        return {static_cast<double>(peakIndex) + delta, true, delta, ""};
    }

    Eigen::Vector2d rayPositionTo2D(
        cv::Point A,
        cv::Point B,
        double    position,
        int       profileLength
    ) {
        // GUARD
        if (profileLength <= 1) {
            return Eigen::Vector2d{(A.x + B.x) / 2.0, (A.y + B.y) / 2.0};
        }

        // COMPUTE (only formula permitted)
        double t = position / static_cast<double>(profileLength - 1);
        t = std::clamp(t, 0.0, 1.0);

        return Eigen::Vector2d{
            A.x + t * (B.x - A.x),
            A.y + t * (B.y - A.y)
        };
    }

} // namespace MathUtils
