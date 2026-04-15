// ============================================================
// File    : GeometryFit.h
// Purpose : Robust geometric fitting (PCA, RANSAC)
// Deps    : Eigen3, C++17 standard library
// Rules   : No OLS | No magic numbers | No std::rand |
//           No silent failures
// ============================================================

#ifndef GEOMETRY_FIT_H
#define GEOMETRY_FIT_H

#include <vector>
#include <Eigen/Dense>

namespace GeometryFit {

    /**
     * @struct LineModel
     * @brief Represents a 2D line defined by a centroid and unit direction.
     */
    struct LineModel {
        Eigen::Vector2d point;      ///< Centroid — a known point on the line
        Eigen::Vector2d direction;  ///< Unit direction vector (always normalized)
        bool            valid;      ///< False if the fit failed

        /**
         * @brief Signed orthogonal distance: d = (p - point).dot(normal).
         * @param p Point to measure.
         * @return d = (p - point).dot(normal), where normal = {-dir.y, dir.x}
         */
        double orthogonalDistance(const Eigen::Vector2d& p) const;
    };

    /**
     * @struct RANSACConfig
     * @brief Configuration for RANSAC line fitting.
     */
    struct RANSACConfig {
        int          maxIterations = 100;
        double       inlierTol     = 0.1;    ///< pixels
        unsigned int seed          = 42;     ///< deterministic seeding
    };

    /**
     * @struct RANSACResult
     * @brief Result of a RANSAC robust fitting process.
     */
    struct RANSACResult {
        LineModel                    line;
        std::vector<Eigen::Vector2d> inliers;
        int                          iterations;
        double                       inlierRatio;
        bool                         valid;
    };

    /**
     * @brief PCA line fit via Eigen::SelfAdjointEigenSolver (ODR, not OLS).
     * @details Largest eigenvalue corresponds to principal axis (line direction).
     */
    LineModel fitLinePCA(const std::vector<Eigen::Vector2d>& points);

    /**
     * @brief RANSAC robust line fitting. Runs fitLinePCA on best inlier set.
     * @details Allocation-free hot loop for performance.
     */
    RANSACResult fitLineRANSAC(
        const std::vector<Eigen::Vector2d>& points,
        const RANSACConfig&                 config = RANSACConfig{}
    );

} // namespace GeometryFit

#endif // GEOMETRY_FIT_H
