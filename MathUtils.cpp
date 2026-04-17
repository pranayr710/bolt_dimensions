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

    std::vector<double> generateGaussianKernel(double sigma, int size) {
        if (size <= 0) return {};
        if (sigma <= 0.0) sigma = EPSILON;

        std::vector<double> kernel(size);
        double sum = 0.0;
        int halfSize = size / 2;

        for (int i = 0; i < size; ++i) {
            double x = static_cast<double>(i - halfSize);
            kernel[i] = std::exp(-(x * x) / (2.0 * sigma * sigma));
            sum += kernel[i];
        }

        // Normalize
        if (sum > 0.0) {
            for (double& v : kernel) v /= sum;
        }

        return kernel;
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
        SubPixelResult res; res.valid = false; res.reason = "Peak at boundary \u2014 no neighbors";
        return res;
    }

        // STEP 2 — Extract neighbors
        const double g_prev = gradient[peakIndex - 1];
        const double g0     = gradient[peakIndex];
        const double g_next = gradient[peakIndex + 1];

        // STEP 3 — Denominator guard (catches flat gradients)
        const double denom = 2.0 * (g_prev + g_next - 2.0 * g0);
        if (std::abs(denom) < EPSILON) {
            SubPixelResult res; res.valid = false; res.reason = "Flat gradient \u2014 denominator near zero";
            return res;
        }

        // STEP 4 — Compute delta
        const double delta = (g_prev - g_next) / denom;

        // STEP 5 — Validity check
        if (std::abs(delta) > DELTA_MAX) {
            SubPixelResult res; res.position = static_cast<double>(peakIndex); 
            res.valid = false; res.delta = delta;
            res.reason = "Delta=" + std::to_string(delta) + " exceeds \u00B10.5";
            return res;
        }

        // STEP 6 — Success
        SubPixelResult res;
        res.position = static_cast<double>(peakIndex) + delta;
        res.valid = true;
        res.delta = delta;
        return res;
    }

    SubPixelResult fitEdgeModelERF(
        const std::vector<double>& profile,
        int                        initialPeakIndex,
        int                        winSize
    ) {
        const int n = static_cast<int>(profile.size());
        if (n < (winSize * 2)) {
            SubPixelResult res; res.valid = false; res.reason = "Profile too short";
            return res;
        }

        // -- 1. ROI Selection (±winSize px around peak) --
        int start = std::max(0, initialPeakIndex - winSize);
        int end   = std::min(n - 1, initialPeakIndex + winSize);
        int numPts = end - start + 1;

        if (numPts < 5) {
            SubPixelResult res; res.valid = false; res.reason = "Insufficient ROI points";
            return res;
        }

        // -- 2. Initialization --
        // f(x) = B + (A/2) * (1 + erf((x-mu)/(sigma*sqrt(2))))
        double mu = static_cast<double>(initialPeakIndex);
        double sigma = 1.5;
        
        // Robust A (contrast) and B (background)
        double valStart = profile[start];
        double valEnd   = profile[end];
        double B = valStart;
        double A = valEnd - valStart;

        Eigen::Vector4d p(mu, sigma, A, B);
        const double SQRT_2PI = std::sqrt(2.0 * M_PI);
        const double SQRT_2   = std::sqrt(2.0);

        // -- 3. Iterative Optimization (Gauss-Newton) --
        int maxIters = 10;
        for (int iter = 0; iter < maxIters; ++iter) {
            Eigen::Matrix4d JtJ = Eigen::Matrix4d::Zero();
            Eigen::Vector4d Jtr = Eigen::Vector4d::Zero();

            double currentRMSE = 0.0;
            mu = p[0]; sigma = p[1]; A = p[2]; B = p[3];

            if (sigma < 0.1) sigma = 0.1; // Guard against collapse

            for (int i = start; i <= end; ++i) {
                double x = static_cast<double>(i);
                double z = (x - mu) / (sigma * SQRT_2);
                double e = std::exp(-z * z);
                double model = B + (A / 2.0) * (1.0 + std::erf(z));
                double r = profile[i] - model;
                currentRMSE += r * r;

                // Partial Derivatives
                double df_dmu = -(A / (sigma * SQRT_2PI)) * e;
                double df_dsig = -(A * (x - mu) / (sigma * sigma * SQRT_2PI)) * e;
                double df_dA = 0.5 * (1.0 + std::erf(z));
                double df_dB = 1.0;

                Eigen::Vector4d grad(df_dmu, df_dsig, df_dA, df_dB);
                JtJ += grad * grad.transpose();
                Jtr += grad * r;
            }

            // Regularization (Levenberg-Marquardt light)
            JtJ += Eigen::Matrix4d::Identity() * 1e-4;

            Eigen::Vector4d dp = JtJ.ldlt().solve(Jtr);
            p += dp;

            if (dp.norm() < 1e-5) break;
        }

        // -- 4. Final Validation --
        mu = p[0]; 
        sigma = std::abs(p[1]);
        
        // Calculate final RMSE
        double finalRMSE = 0.0;
        for (int i = start; i <= end; ++i) {
            double z = (static_cast<double>(i) - mu) / (sigma * SQRT_2);
            double model = p[3] + (p[2] / 2.0) * (1.0 + std::erf(z));
            double r = profile[i] - model;
            finalRMSE += r * r;
        }
        finalRMSE = std::sqrt(finalRMSE / numPts);

        SubPixelResult res;
        res.position = mu;
        res.rmse = finalRMSE;
        res.sigma = sigma;
        res.valid = (mu >= start && mu <= end && sigma < 10.0 && finalRMSE < 20.0);
        if (!res.valid) res.reason = "Fit diverged or high error";

        return res;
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

double calculateMedianDiameter(const std::vector<Eigen::Vector2d>& top, const std::vector<Eigen::Vector2d>& bottom) {
    if (top.empty() || bottom.empty()) return 0.0;
    std::vector<double> diffs;
    size_t n = std::min(top.size(), bottom.size());
    for (size_t i = 0; i < n; ++i) {
        diffs.push_back(std::abs(bottom[i].y() - top[i].y()));
    }
    if (diffs.empty()) return 0.0;
    std::sort(diffs.begin(), diffs.end());
    return diffs[diffs.size() / 2];
}

} // namespace MathUtils
