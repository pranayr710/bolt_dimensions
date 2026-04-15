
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
    );

    /**
     * @brief Helper to create a zoomed-in ROI around the center of detected points.
     */
    cv::Mat createZoomedROI(
        const cv::Mat&                      displayImg,
        const std::vector<Eigen::Vector2d>& inliers,
        int                                 zoomFactor = 5
    );

} // namespace VisualizationUtils

#endif // VISUALIZATION_UTILS_H
