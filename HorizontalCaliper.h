#ifndef HORIZONTAL_CALIPER_H
#define HORIZONTAL_CALIPER_H

#include <vector>
#include <iostream>
#include <iomanip>
#include <chrono>
#include <opencv2/opencv.hpp>
#include <Eigen/Dense>

#include "MathUtils.h"
#include "GeometryFit.h"
#include "FilterUtils.h"
#include "EdgePairDetector.h"

namespace HorizontalCaliper {

    struct HorizontalResult {
        double diameter = 0.0;
        GeometryFit::LineModel leftLine;
        GeometryFit::LineModel rightLine;
        std::vector<Eigen::Vector2d> leftPoints;
        std::vector<Eigen::Vector2d> rightPoints;
        std::vector<Eigen::Vector2d> leftUnfiltered;
        std::vector<Eigen::Vector2d> rightUnfiltered;
        std::vector<std::pair<cv::Point, cv::Point>> rays;
        bool valid = false;
    };

    /**
     * @brief Horizontal measurement (Left -> Right) using horizontal rays.
     * @details Reuses sub-pixel signal processing while enforcing sequential edge detection.
     */
    inline HorizontalResult run(
        const cv::Mat& img, 
        const cv::Rect& roi, 
        int N_RAYS = 100, 
        MathUtils::SubpixelMethod method = MathUtils::SubpixelMethod::ERF_MODEL
    ) {
        HorizontalResult result;
        if (img.empty()) return result;

        double y_step = (double)roi.height / (N_RAYS - 1);
        std::vector<double> widths;

        for (int i = 0; i < N_RAYS; ++i) {
            int y_coord = static_cast<int>(std::round(roi.y + i * y_step));
            if (y_coord < 0 || y_coord >= img.rows) continue;

            cv::Point A(roi.x, y_coord);
            cv::Point B(roi.x + roi.width, y_coord);
            result.rays.push_back({A, B});

            auto profile = MathUtils::extractProfile(img, A, B);
            if (profile.size() < 40) continue; // Minimum length for stable detection

            std::vector<double> kernel(
                MathUtils::DEFAULT_KERNEL, 
                MathUtils::DEFAULT_KERNEL + MathUtils::DEFAULT_KERNEL_SIZE
            );
            auto smoothed = MathUtils::gaussianSmooth1D(profile, kernel);
            auto gradient = MathUtils::computeGradient(smoothed);
            
            auto pair = EdgePairDetector::findEdgePairs(gradient, 2.0, 20); // Sensitive Threshold
            if (!pair.valid) continue;

            MathUtils::SubPixelResult resL, resR;
            if (method == MathUtils::SubpixelMethod::ERF_MODEL) {
                resL = MathUtils::fitEdgeModelERF(profile, pair.firstIdx);
                resR = MathUtils::fitEdgeModelERF(profile, pair.secondIdx);
            } else {
                resL = MathUtils::parabolicInterpolate(gradient, pair.firstIdx);
                resR = MathUtils::parabolicInterpolate(gradient, pair.secondIdx);
            }

            if (!resL.valid || !resR.valid) continue;

            double x_left = roi.x + resL.position;
            double x_right = roi.x + resR.position;
            double width = x_right - x_left;

            // Width constraints (Diameter: 50 to 1200)
            if (width < 50 || width > 1200) continue;

            auto valL = FilterUtils::validateRay(gradient, pair.firstIdx, resL);
            auto valR = FilterUtils::validateRay(gradient, pair.secondIdx, resR);

            if (valL.valid) result.leftUnfiltered.push_back({x_left, (double)y_coord});
            if (valR.valid) result.rightUnfiltered.push_back({x_right, (double)y_coord});
            
            if (valL.valid && valR.valid) {
                widths.push_back(width);
            }
        }

        // Apply Consistency Filter (Median check)
        result.leftPoints = FilterUtils::applyConsistencyFilter(result.leftUnfiltered);
        result.rightPoints = FilterUtils::applyConsistencyFilter(result.rightUnfiltered);

        if (result.leftPoints.size() < 20 || result.rightPoints.size() < 20) return result;

        GeometryFit::RANSACConfig cfg;
        cfg.inlierTol = 2.0; cfg.maxIterations = 500;

        auto resL = GeometryFit::fitLineRANSAC(result.leftPoints, cfg);
        auto resR = GeometryFit::fitLineRANSAC(result.rightPoints, cfg);

        if (resL.valid && resR.valid) {
            result.leftLine = resL.line;
            result.rightLine = resR.line;
            // Orthogonal diameter
            Eigen::Vector2d normalL(-resL.line.direction.y(), resL.line.direction.x());
            result.diameter = std::abs((resR.line.point - resL.line.point).dot(normalL.normalized()));
            result.valid = true;
        }

        return result;
    }

} // namespace HorizontalCaliper

#endif // HORIZONTAL_CALIPER_H
