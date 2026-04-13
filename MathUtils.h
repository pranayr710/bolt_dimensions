// ============================================================
// File    : MathUtils.h
// Purpose : 1D signal processing for sub-pixel edge detection
// Deps    : OpenCV, Eigen3, C++17 standard library
// Rules   : No OLS | No GaussianBlur | No magic numbers |
//           No std::rand | No silent failures
// ============================================================

#ifndef MATH_UTILS_H
#define MATH_UTILS_H

#include <vector>
#include <string>
#include <opencv2/core.hpp>
#include <Eigen/Dense>

namespace MathUtils {

    // -- Constants (zero magic numbers permitted elsehwere) --------------
    inline constexpr double      EPSILON          = 1e-9;
    inline constexpr double      DELTA_MAX        = 0.5;
    inline constexpr std::size_t MIN_PROFILE_LEN  = 5;
    inline constexpr double      DEFAULT_KERNEL[] = {
        1.0/16.0, 4.0/16.0, 6.0/16.0, 4.0/16.0, 1.0/16.0
    };
    inline constexpr std::size_t DEFAULT_KERNEL_SIZE = 5;

    // -- Structures --------------------------------------------------------
    struct SubPixelResult {
        double      position = 0.0;     ///< peakIndex + delta (valid if true)
        bool        valid    = false;   ///< false on any validation failure
        double      delta    = 0.0;     ///< always populated for diagnostics
        std::string reason   = "";      ///< rejection string if !valid
    };

    // -- Functions --------------------------------------------------------─

    /**
     * @brief Extract grayscale intensities along line A to B via cv::LineIterator.
     * @details Implements safety bounds clamping internally.
     */
    std::vector<double> extractProfile(
        const cv::Mat& img,
        cv::Point      A,
        cv::Point      B
    );

    /**
     * @brief Convolve 1D signal with normalized Gaussian kernel (zero-padded).
     */
    std::vector<double> gaussianSmooth1D(
        const std::vector<double>& signal,
        const std::vector<double>& kernel
    );

    /**
     * @brief Central difference gradient (forward/backward at boundaries).
     */
    std::vector<double> computeGradient(const std::vector<double>& signal);

    /**
     * @brief Index of max absolute gradient value.
     */
    int findPeakGradientIndex(const std::vector<double>& gradient);

    /**
     * @brief Parabolic fit on 3 gradient values around peak for sub-pixel edge.
     */
    SubPixelResult parabolicInterpolate(
        const std::vector<double>& gradient,
        int                        peakIndex
    );

    /**
     * @brief Convert fractional ray index (0.0 to len-1) to 2D image coordinates.
     */
    Eigen::Vector2d rayPositionTo2D(
        cv::Point A,
        cv::Point B,
        double    position,
        int       profileLength
    );

} // namespace MathUtils

#endif // MATH_UTILS_H
