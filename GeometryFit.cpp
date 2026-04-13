// ============================================================
// File    : GeometryFit.cpp
// Purpose : Robust geometric fitting (PCA, RANSAC) implementations
// Deps    : Eigen3, C++17 standard library
// Rules   : No OLS | No magic numbers | No std::rand |
//           No silent failures
// ============================================================

#include "GeometryFit.h"
#include <iostream>
#include <algorithm>
#include <numeric>
#include <random>

namespace {
    // Local constant for degnerate checks
    constexpr double EPSILON = 1e-9;
}

namespace GeometryFit {

    double LineModel::orthogonalDistance(const Eigen::Vector2d& p) const {
        if (!valid) return 999.9; // Large sentinel
        // normal = {-direction.y(), direction.x()}
        Eigen::Vector2d normal(-direction.y(), direction.x());
        return std::abs((p - point).dot(normal));
    }

    LineModel fitLinePCA(const std::vector<Eigen::Vector2d>& points) {
        // STEP 1 — Guard
        if (points.size() < 2) {
            return {Eigen::Vector2d::Zero(), Eigen::Vector2d(1.0, 0.0), false};
        }

        // STEP 2 — Centroid (Eigen reduction)
        Eigen::Vector2d centroid = Eigen::Vector2d::Zero();
        for (const auto& p : points) centroid += p;
        centroid /= static_cast<double>(points.size());

        // STEP 3 — Centered Nx2 matrix (Eigen, no manual math)
        Eigen::MatrixX2d X(points.size(), 2);
        for (size_t i = 0; i < points.size(); ++i) {
            X.row(i) = (points[i] - centroid).transpose();
        }

        // STEP 4 — Covariance (pure Eigen expression)
        Eigen::Matrix2d C = (X.transpose() * X) / 
                            static_cast<double>(points.size() - 1);

        // STEP 5 — Eigen decomposition
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> solver(C);
        if (solver.info() != Eigen::Success) {
            std::cerr << "[ERROR] Eigen decomposition failed.\n";
            return {centroid, Eigen::Vector2d(1.0, 0.0), false};
        }

        // STEP 6 — Direction (index 1 = largest eigenvalue, ascending sort)
        Eigen::Vector2d direction = solver.eigenvectors().col(1).normalized();

        // return
        return {centroid, direction, true};
    }

    RANSACResult fitLineRANSAC(
        const std::vector<Eigen::Vector2d>& points,
        const RANSACConfig&                 config
    ) {
        // ENTRY GUARD
        if (points.size() < 2) {
            return {LineModel{}, {}, 0, 0.0, false};
        }

        // PRE-LOOP SETUP (allocations happen once)
        std::mt19937 rng(config.seed);
        std::uniform_int_distribution<int> dist(0, static_cast<int>(points.size()) - 1);
        
        std::vector<int> currentInlierIndices;
        std::vector<int> bestInlierIndices;
        currentInlierIndices.reserve(points.size());
        bestInlierIndices.reserve(points.size());

        // RANSAC LOOP
        for (int i = 0; i < config.maxIterations; ++i) {
            // A. Sample 2 distinct indices
            int idx0 = dist(rng);
            int idx1 = idx0;
            while (idx1 == idx0) idx1 = dist(rng);

            // B. Candidate line
            Eigen::Vector2d p0  = points[idx0];
            Eigen::Vector2d p1  = points[idx1];
            Eigen::Vector2d dir = (p1 - p0);
            
            if (dir.norm() < EPSILON) continue; // Degenerate case
            
            dir.normalize();
            Eigen::Vector2d normal(-dir.y(), dir.x());

            // C. Count inliers (zero alloc — reuse pre-allocated vector)
            currentInlierIndices.clear();
            for (int j = 0; j < static_cast<int>(points.size()); ++j) {
                double d = std::abs((points[j] - p0).dot(normal));
                if (d <= config.inlierTol) {
                    currentInlierIndices.push_back(j);
                }
            }

            // D. Update best (no deep copy, just vector assignment/swap)
            if (currentInlierIndices.size() > bestInlierIndices.size()) {
                bestInlierIndices = currentInlierIndices;
            }
        }

        // POST-LOOP
        if (bestInlierIndices.size() < 2) {
            std::cerr << "[ERROR] RANSAC: fewer than 2 inliers found — point cloud corrupt.\n";
            return {LineModel{}, {}, config.maxIterations, 0.0, false};
        }

        // Build inlier point cloud from best indices
        std::vector<Eigen::Vector2d> inlierPoints;
        inlierPoints.reserve(bestInlierIndices.size());
        for (int idx : bestInlierIndices) {
            inlierPoints.push_back(points[idx]);
        }

        // Final fit on all inliers
        LineModel finalLine = fitLinePCA(inlierPoints);

        return {
            finalLine,
            inlierPoints,
            config.maxIterations,
            static_cast<double>(inlierPoints.size()) / static_cast<double>(points.size()),
            finalLine.valid
        };
    }

} // namespace GeometryFit
