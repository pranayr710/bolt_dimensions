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
            double sx = (double)img.cols / 1280.0;
            double sy = (double)img.rows / 800.0;

            if (profile.size() < static_cast<int>(40 * sx)) continue;

            // ADAPTIVE SMOOTHING
            std::vector<double> kernel;
            if (img.cols >= 5000) {
                kernel = MathUtils::generateGaussianKernel(3.0, 15);
            } else {
                kernel = MathUtils::generateGaussianKernel(1.0, 5);
            }
            
            auto smoothed = MathUtils::gaussianSmooth1D(profile, kernel);
            auto gradient = MathUtils::computeGradient(smoothed);
            
            auto pair = EdgePairDetector::findEdgePairs(gradient, 2.0, static_cast<int>(20 * sx));
            if (!pair.valid) continue;

            MathUtils::SubPixelResult resL, resR;
            if (method == MathUtils::SubpixelMethod::ERF_MODEL) {
                int adaptiveWin = static_cast<int>(10.0 * std::max(sx, sy));
                resL = MathUtils::fitEdgeModelERF(profile, pair.firstIdx, adaptiveWin);
                resR = MathUtils::fitEdgeModelERF(profile, pair.secondIdx, adaptiveWin);
            } else {
                resL = MathUtils::parabolicInterpolate(gradient, pair.firstIdx);
                resR = MathUtils::parabolicInterpolate(gradient, pair.secondIdx);
            }

            if (!resL.valid || !resR.valid) continue;

            double x_left = roi.x + resL.position;
            double x_right = roi.x + resR.position;
            double width = x_right - x_left;

            if (width < (50 * sx) || width > (1200 * sx)) continue;

            auto valL = FilterUtils::validateRay(gradient, pair.firstIdx, resL);
            auto valR = FilterUtils::validateRay(gradient, pair.secondIdx, resR);

            if (valL.valid) result.leftUnfiltered.push_back({x_left, (double)y_coord});
            if (valR.valid) result.rightUnfiltered.push_back({x_right, (double)y_coord});
            
            if (valL.valid && valR.valid) {
                widths.push_back(width);
            }
        }

        result.leftPoints = FilterUtils::applyConsistencyFilter(result.leftUnfiltered);
        result.rightPoints = FilterUtils::applyConsistencyFilter(result.rightUnfiltered);

        if (result.leftPoints.size() < 40 || result.rightPoints.size() < 40) return result;

        GeometryFit::RANSACConfig cfg;
        double sx = (double)img.cols / 1280.0;
        cfg.inlierTol = 1.5 * sx; cfg.maxIterations = 500;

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
