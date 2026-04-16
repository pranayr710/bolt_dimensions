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

    void drawDimensionArrow(
        cv::Mat& display,
        const cv::Point2f& p1,
        const cv::Point2f& p2,
        const cv::Scalar& color,
        const std::string& text
    ) {
        // Draw the main line
        cv::line(display, p1, p2, color, 2, cv::LINE_AA);

        // Calculate direction and perpendicular vectors
        cv::Point2f dir = p2 - p1;
        float len = static_cast<float>(cv::norm(dir));
        if (len < 5.0f) return;
        dir /= len;
        cv::Point2f perp(-dir.y, dir.x);

        float arrowSize = 15.0f;
        auto drawArrowHead = [&](const cv::Point2f& tip, const cv::Point2f& d) {
            cv::Point2f side1 = tip - d * arrowSize + perp * (arrowSize * 0.5f);
            cv::Point2f side2 = tip - d * arrowSize - perp * (arrowSize * 0.5f);
            std::vector<cv::Point> pts = {tip, side1, side2};
            cv::fillConvexPoly(display, pts, color, cv::LINE_AA);
        };

        drawArrowHead(p1, -dir);
        drawArrowHead(p2, dir);

        // Draw Text Background
        cv::Point2f mid = (p1 + p2) * 0.5f;
        int baseline = 0;
        cv::Size textSize = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, 0.8, 2, &baseline);
        cv::Rect textRect(mid.x - textSize.width / 2 - 5, mid.y - textSize.height / 2 - 5, textSize.width + 10, textSize.height + 10);
        
        cv::Mat roi = display(textRect & cv::Rect(0, 0, display.cols, display.rows));
        cv::Mat black(roi.size(), CV_8UC3, cv::Scalar(0, 0, 0));
        cv::addWeighted(roi, 0.3, black, 0.7, 0, roi);
        
        cv::putText(display, text, cv::Point(mid.x - textSize.width / 2, mid.y + textSize.height / 2),
                    cv::FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv::LINE_AA);
    }

    cv::Mat renderDiagnostics(
        const cv::Mat&                      grayImg,
        const std::vector<Eigen::Vector2d>& allPoints,
        const std::vector<int>&             inlierIndices,
        const GeometryFit::LineModel&      fittedLine1,
        const GeometryFit::LineModel&      fittedLine2,
        const std::vector<RayData>&         sampleRays,
        const cv::Rect&                     roi,
        const cv::Scalar&                   tintColor,
        const std::string&                  label,
        double                              measurementMm
    ) {
        cv::Mat display;
        if (grayImg.channels() == 1)
            cv::cvtColor(grayImg, display, cv::COLOR_GRAY2BGR);
        else
            grayImg.copyTo(display);

        // 1. Draw ROI boundaries explicitly (High Contrast)
        cv::rectangle(display, roi, cv::Scalar(255, 255, 255), 3);
        cv::rectangle(display, roi, tintColor, 1);

        // 2. Draw Sample Rays (Subtle)
        for (const auto& ray : sampleRays) {
            cv::line(display, ray.A, ray.B, cv::Scalar(100, 100, 100), 1, cv::LINE_4);
        }

        // 3. Draw Fitted Lines (Bold)
        auto drawBoldLine = [&](const GeometryFit::LineModel& line, const cv::Scalar& color) {
            if (!line.valid) return;
            cv::Point2f p1(static_cast<float>(line.point.x() - 5000 * line.direction.x()), 
                           static_cast<float>(line.point.y() - 5000 * line.direction.y()));
            cv::Point2f p2(static_cast<float>(line.point.x() + 5000 * line.direction.x()), 
                           static_cast<float>(line.point.y() + 5000 * line.direction.y()));
            cv::line(display, p1, p2, color, 4, cv::LINE_AA);
            cv::line(display, p1, p2, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
        };
        drawBoldLine(fittedLine1, cv::Scalar(0, 255, 0));      // Primary: Green
        drawBoldLine(fittedLine2, cv::Scalar(0, 255, 255));    // Secondary: Yellow

        // 4. Draw edge points
        for (size_t i = 0; i < allPoints.size(); ++i) {
            cv::Point2f p(static_cast<float>(allPoints[i].x()), static_cast<float>(allPoints[i].y()));
            cv::Scalar color = (i % 2 == 0) ? cv::Scalar(255, 0, 0) : cv::Scalar(0, 0, 255);
            cv::circle(display, p, 4, color, -1, cv::LINE_AA);
        }

        // 5. Draw Dimension Arrow & Measurement
        if (fittedLine1.valid && fittedLine2.valid) {
            cv::Point2f pMid1(static_cast<float>(fittedLine1.point.x()), static_cast<float>(fittedLine1.point.y()));
            // Project pMid1 onto fittedLine2 along normal
            Eigen::Vector2d normal1(-fittedLine1.direction.y(), fittedLine1.direction.x());
            double dist = (fittedLine2.point - fittedLine1.point).dot(normal1);
            cv::Point2f pMid2 = pMid1 + cv::Point2f(static_cast<float>(normal1.x() * dist), 
                                                 static_cast<float>(normal1.y() * dist));
            
            std::stringstream ss;
            ss << label;
            if (measurementMm > 0) ss << ": " << std::fixed << std::setprecision(4) << measurementMm << " mm";
            
            drawDimensionArrow(display, pMid1, pMid2, cv::Scalar(255, 255, 255), ss.str());
        } else {
            // Background label
            cv::putText(display, label, cv::Point(roi.x + 10, roi.y + 50), 
                        cv::FONT_HERSHEY_SIMPLEX, 1.5, tintColor, 3, cv::LINE_AA);
        }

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

        int cropSize = 150; // Larger crop for better context
        int x = std::clamp(static_cast<int>(center.x()) - cropSize / 2, 0, displayImg.cols - cropSize);
        int y = std::clamp(static_cast<int>(center.y()) - cropSize / 2, 0, displayImg.rows - cropSize);

        cv::Mat roi = displayImg(cv::Rect(x, y, cropSize, cropSize)).clone();
        cv::Mat zoomed;
        cv::resize(roi, zoomed, cv::Size(), zoomFactor, zoomFactor, cv::INTER_NEAREST);

        // Add border and label
        cv::rectangle(zoomed, cv::Point(0, 0), cv::Point(zoomed.cols - 1, zoomed.rows - 1), cv::Scalar(255, 255, 255), 4);
        cv::putText(zoomed, "High-Res Zoom (Shaft/Shoulder)", cv::Point(20, 40), 
                    cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(255, 255, 255), 2, cv::LINE_AA);

        return zoomed;
    }

    cv::Mat renderLandmarks(
        const cv::Mat& img,
        const double p1,
        const double p2,
        const double p4,
        const double p5,
        const double p7
    ) {
        cv::Mat display;
        if (img.channels() == 1) cv::cvtColor(img, display, cv::COLOR_GRAY2BGR);
        else display = img.clone();

        auto drawP = [&](double x, const std::string& label, const cv::Scalar& color) {
            if (x < 0 || x >= display.cols) return;
            cv::line(display, cv::Point((int)x, 0), cv::Point((int)x, display.rows-1), color, 4);
            cv::putText(display, label, cv::Point((int)x + 10, 100), cv::FONT_HERSHEY_SIMPLEX, 2.5, color, 5);
            cv::putText(display, "(" + std::to_string((int)x) + ")", cv::Point((int)x + 10, 180), cv::FONT_HERSHEY_SIMPLEX, 1.8, color, 3);
        };

        drawP(p1, "P1: Start", cv::Scalar(0, 255, 255));      // Yellow
        drawP(p2, "P2: Thrd End", cv::Scalar(255, 0, 255));  // Magenta
        drawP(p4, "P4: Shk End", cv::Scalar(0, 255, 0));     // Green
        drawP(p5, "P5: Head Start", cv::Scalar(255, 255, 0)); // Cyan
        drawP(p7, "P7: End", cv::Scalar(0, 0, 255));        // Red

        return display;
    }

} // namespace VisualizationUtils
