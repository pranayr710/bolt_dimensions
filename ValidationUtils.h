// ============================================================
// File    : ValidationUtils.h
// Purpose : 10/10 Industrial Metrology Validation & Confidence
// Rules   : Orthogonal Error | Realistic Noise | Dynamic Norm
//           No OLS | No magic numbers | No std::rand
// ============================================================

#ifndef VALIDATION_UTILS_H
#define VALIDATION_UTILS_H

#include <vector>
#include <string>
#include <Eigen/Dense>
#include "GeometryFit.h"
#include "MathUtils.h"

namespace ValidationUtils {

    /**
     * @struct ValidationMetrics
     * @brief Final report metrics for the validation output block.
     */
    struct ValidationMetrics {
        double absoluteError;    ///< Mean Absolute Orthogonal Error
        double repeatabilitySigma;
        double confidenceAvg;
        double confidenceMin;
        double weightedFitShift;
        bool   angleRobustness;

        // Dual-edge extensions
        double diameterAvg;
        double diameterSigma;
    };

    /**
     * @brief Generate synthetic edge points with Gaussian + Salt/Pepper noise.
     * @param trueLine The ground truth line model.
     * @param numPoints Number of points to generate.
     * @param noiseSigma Gaussian noise levels (1.0-3.0 intensity equivalents).
     * @param outlierRatio 0.01 to 0.02 (Salt & Pepper).
     */
    std::vector<Eigen::Vector2d> generateSyntheticEdgePoints(
        const GeometryFit::LineModel& trueLine,
        int                           numPoints,
        double                        noiseSigma,
        double                        outlierRatio = 0.01
    );

    /**
     * @brief FIX 1: STRICT Orthogonal distance from ground truth line.
     */
    double computeMeanAbsoluteOrthogonalError(
        const std::vector<Eigen::Vector2d>& detectedPoints,
        const GeometryFit::LineModel&      groundTruthLine
    );

    /**
     * @brief FIX 4: Dynamic normalization for confidence scoring.
     */
    double computeConfidence(
        const std::vector<double>& gradient,
        int                        peakIndex,
        double                     delta
    );

    /**
     * @brief Module 4: Weighted PCA via weighted covariance matrix.
     */
    GeometryFit::LineModel fitLineWeighted(
        const std::vector<Eigen::Vector2d>& points,
        const std::vector<double>&          weights
    );

    /**
     * @brief Print final [VALIDATION] diagnostic block (FIX 7).
     */
    void printValidationBlock(const ValidationMetrics& m);

} // namespace ValidationUtils

#endif // VALIDATION_UTILS_H
