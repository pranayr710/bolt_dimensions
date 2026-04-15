// ============================================================
// File    : VisualizationUtils.cpp
// Purpose : 10/10 Industrial Visualization & Measurement Layer
// Rules   : Inlier/Outlier | Deviation Lines | Zoom ROI
//           No algorithm changes | Minimal performance impact
// ============================================================

#include "VisualizationUtils.h"
#include <iomanip>
#include <sstream>
#include <opencv2/imgproc.hpp>

namespace VisualizationUtils {

    // -- Internal Helpers --------------------------------------------------

    void drawInliersOutliers(
        cv::Mat&                            display,
        const std::vector<Eigen::Vector2d>& allPoints,
        const std::vector<int>&             inlierIndices
    ) {
        // Create an inlier mask for efficient lookup
        std::vector<bool> inlierMask(allPoints.size(), false);
        for (int idx : inlierIndices) {
            if (idx >= 0 && idx < (int)allPoints.size()) {
                inlierMask[idx] = true;
            }
        }

        for (size_t i = 0; i < allPoints.size(); ++i) {
            cv::Point2f p(static_cast<float>(allPoints[i].x()), 
                         static_cast<float>(allPoints[i].y()));
            
            // GREEN for inliers, RED for outliers/filtered
            cv::Scalar color = inlierMask[i] ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 0, 255);
            
            cv::circle(display, p, 2, color, -1, cv::LINE_AA);
        }
    }

    void drawFittedLine(
        cv::Mat&                      display,
        const GeometryFit::LineModel& line
    ) {
        if (!line.valid) return;

        // Extend the line across the image dimensions
        float width  = static_cast<float>(display.cols);
        float height = static_cast<float>(display.rows);
        
        cv::Point2f p1(static_cast<float>(line.point.x() - 2000 * line.direction.x()), 
                       static_cast<float>(line.point.y() - 2000 * line.direction.y()));
        cv::Point2f p2(static_cast<float>(line.point.x() + 2000 * line.direction.x()), 
                       static_cast<float>(line.point.y() + 2000 * line.direction.y()));

        cv::line(display, p1, p2, cv::Scalar(0, 255, 0), 1, cv::LINE_AA);
    }

    void drawMeasurementDeviation(
        cv::Mat&                            display,
        const std::vector<Eigen::Vector2d>& allPoints,
        const std::vector<int>&             inlierIndices,
        const GeometryFit::LineModel&      line
    ) {
        if (!line.valid) return;

        Eigen::Vector2d normal(-line.direction.y(), line.direction.x());

        for (int idx : inlierIndices) {
            if (idx < 0 || idx >= (int)allPoints.size()) continue;

            const auto& p = allPoints[idx];
            // Orthogonal projection onto the line
            double d = (p - line.point).dot(normal);
            Eigen::Vector2d projected = p - normal * d;

            cv::Point2f p_start(static_cast<float>(p.x()), static_cast<float>(p.y()));
            cv::Point2f p_end(static_cast<float>(projected.x()), static_cast<float>(projected.y()));

            // Very thin deviation line
            cv::line(display, p_start, p_end, cv::Scalar(0, 200, 200), 1, cv::LINE_AA);
        }
    }

    void drawMeanReferenceLine(
        cv::Mat& display,
        double   meanX
    ) {
        cv::line(display, 
                 cv::Point2f(static_cast<float>(meanX), 0.0f), 
                 cv::Point2f(static_cast<float>(meanX), static_cast<float>(display.rows)), 
                 cv::Scalar(255, 255, 255), 1, cv::LINE_8);
    }

    void drawSampleRays(
        cv::Mat&                    display,
        const std::vector<RayData>& rays
    ) {
        for (const auto& ray : rays) {
            cv::line(display, ray.A, ray.B, cv::Scalar(255, 255, 0), 1, cv::LINE_AA);
        }
    }

    void drawMetricsOverlay(
        cv::Mat&                                  display,
        const ValidationUtils::ValidationMetrics& m,
        int                                       numInliers,
        double                                    meanX,
        double                                    variation
    ) {
        // Semi-transparent background for readability (FIX 4.5/5)
        cv::Rect overlay(10, 10, 250, 140);
        cv::Mat roi = display(overlay);
        cv::Mat color(roi.size(), CV_8UC3, cv::Scalar(0, 0, 0));
        cv::addWeighted(color, 0.4, roi, 0.6, 0, roi);

        auto put_text = [&](const std::string& text, int line) {
            cv::putText(display, text, cv::Point(15, 30 + line * 20), 
                        cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
        };

        std::stringstream s1, s2, s3, s4, s5;
        s1 << "Abs Error : " << std::fixed << std::setprecision(4) << m.absoluteError << " px";
        s2 << "Repeat σ  : " << std::fixed << std::setprecision(4) << m.repeatabilitySigma << " px";
        s3 << "Confidence: " << std::fixed << std::setprecision(3) << m.confidenceAvg << " (min: " << m.confidenceMin << ")";
        s4 << "Inliers   : " << numInliers;
        s5 << "Mean X    : " << std::fixed << std::setprecision(2) << meanX << " px (\u00B1" << variation << ")";

        put_text(s1.str(), 0);
        put_text(s2.str(), 1);
        put_text(s3.str(), 2);
        put_text(s4.str(), 3);
        put_text(s5.str(), 4);
    }

    // -- Main Functions ----------------------------------------------------

    cv::Mat renderDiagnostics(
        const cv::Mat&                      grayImg,
        const std::vector<Eigen::Vector2d>& allPoints,
        const std::vector<int>&             inlierIndices,
        const GeometryFit::LineModel&      fittedLine1,
        const GeometryFit::LineModel&      fittedLine2,
        const std::vector<RayData>&         sampleRays,
        const cv::Rect&                     roi,
        const cv::Scalar&                   tintColor,
        const std::string&                  label
    ) {
        cv::Mat display;
        cv::cvtColor(grayImg, display, cv::COLOR_GRAY2BGR);

        // 1. Draw ROI Tint
        cv::Mat roiOverlay = display(roi).clone();
        cv::Mat tint(roiOverlay.size(), CV_8UC3, tintColor);
        cv::addWeighted(roiOverlay, 0.6, tint, 0.4, 0, roiOverlay);
        roiOverlay.copyTo(display(roi));
        cv::rectangle(display, roi, cv::Scalar(255, 255, 255), 2);

        // 2. Draw Sample Rays (Thin lines)
        for (const auto& ray : sampleRays) {
            cv::line(display, ray.A, ray.B, tintColor + cv::Scalar(50, 50, 50), 1, cv::LINE_AA);
        }

        // 3. Draw Fitted Lines (Green and Yellow)
        auto drawLongLine = [&](const GeometryFit::LineModel& line, const cv::Scalar& color) {
            if (!line.valid) return;
            cv::Point2f p1(static_cast<float>(line.point.x() - 5000 * line.direction.x()), 
                           static_cast<float>(line.point.y() - 5000 * line.direction.y()));
            cv::Point2f p2(static_cast<float>(line.point.x() + 5000 * line.direction.x()), 
                           static_cast<float>(line.point.y() + 5000 * line.direction.y()));
            cv::line(display, p1, p2, color, 3, cv::LINE_AA);
        };
        drawLongLine(fittedLine1, cv::Scalar(0, 255, 0));      // Green
        drawLongLine(fittedLine2, cv::Scalar(0, 255, 255));    // Yellow

        // 4. Draw edge points (Red/Blue)
        for (size_t i = 0; i < allPoints.size(); ++i) {
            cv::Point2f p(static_cast<float>(allPoints[i].x()), 
                         static_cast<float>(allPoints[i].y()));
            // Colors from reference: Blue for one side, Red for another
            cv::Scalar color = (i % 2 == 0) ? cv::Scalar(255, 0, 0) : cv::Scalar(0, 0, 255);
            cv::circle(display, p, 3, color, -1, cv::LINE_AA);
        }

        // 5. Large Label Text
        cv::putText(display, label, cv::Point(50, 100), 
                    cv::FONT_HERSHEY_SIMPLEX, 2.5, tintColor, 5, cv::LINE_AA);

        return display;
    }

    cv::Mat createZoomedROI(
        const cv::Mat&                      displayImg,
        const std::vector<Eigen::Vector2d>& inliers,
        int                                 zoomFactor
    ) {
        if (inliers.empty()) return cv::Mat();

        // Target: Center of inliers
        Eigen::Vector2d center(0, 0);
        for (const auto& p : inliers) center += p;
        center /= static_cast<double>(inliers.size());

        int cropSize = 50; // pixels in original image
        int x = std::clamp(static_cast<int>(center.x()) - cropSize / 2, 0, displayImg.cols - cropSize);
        int y = std::clamp(static_cast<int>(center.y()) - cropSize / 2, 0, displayImg.rows - cropSize);

        cv::Mat roi = displayImg(cv::Rect(x, y, cropSize, cropSize)).clone();
        cv::Mat zoomed;
        cv::resize(roi, zoomed, cv::Size(), zoomFactor, zoomFactor, cv::INTER_NEAREST);

        // Add border and label
        cv::rectangle(zoomed, cv::Point(0, 0), cv::Point(zoomed.cols - 1, zoomed.rows - 1), cv::Scalar(255, 255, 255), 2);
        cv::putText(zoomed, "Zoom x" + std::to_string(zoomFactor), cv::Point(10, 30), 
                    cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 255, 255), 2, cv::LINE_AA);

        return zoomed;
    }

} // namespace VisualizationUtils
