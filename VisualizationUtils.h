
#ifndef VISUALIZATION_UTILS_H
#define VISUALIZATION_UTILS_H

#include <vector>
#include <string>
#include <opencv2/core.hpp>
#include <Eigen/Dense>
#include "GeometryFit.h"
#include "ValidationUtils.h"

namespace VisualizationUtils {

    /**
     * @struct RayData
     * @brief Stores ray geometry for drawing sample rays.
     */
    struct RayData {
        cv::Point A;
        cv::Point B;
    };

    /**
     * @brief The primary entry point for the visualization layer.
     * @details Renders all diagnostics and returns a BGR image.
     */
    /**
     * @brief Renders a high-visibility diagnostic view.
     * @param grayImg Original gray image.
     * @param allPoints Detected edge points.
     * @param inlierIndices Indices of inliers from robust fitting.
     * @param fittedLine1 First boundary line.
     * @param fittedLine2 Second boundary line.
     * @param sampleRays Scan lines used.
     * @param roi Region of Interest.
     * @param tintColor Color for the ROI overlay.
     * @param label Dimension name (e.g., "Hex A/F", "Shoulder").
     * @param measurementMm The measured value to display (optional, <= 0 to hide).
     * @return Annotated BGR image.
     */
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
        double                              measurementMm = -1.0
    );

    /**
     * @brief Draws a dimension line with arrows between two parallel lines.
     */
    void drawDimensionArrow(
        cv::Mat& display,
        const cv::Point2f& p1,
        const cv::Point2f& p2,
        const cv::Scalar& color,
        const std::string& text
    );

    /**
     * @brief Helper to create a zoomed-in ROI around the center of detected points.
     */
    cv::Mat createZoomedROI(
        const cv::Mat&                      displayImg,
        const std::vector<Eigen::Vector2d>& inliers,
        int                                 zoomFactor = 5
    );

    /**
     * @brief Renders the sequence of bolt landmarks (P1-P7) for verification.
     */
    cv::Mat renderLandmarks(
        const cv::Mat& img,
        const double p1,
        const double p2,
        const double p4,
        const double p5,
        const double p7
    );

} // namespace VisualizationUtils

#endif // VISUALIZATION_UTILS_H
