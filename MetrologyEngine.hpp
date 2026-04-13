#pragma once

#include <string>
#include <vector>
#include <opencv2/opencv.hpp>
#include <Eigen/Dense>

#if defined(_WIN32)
    #if defined(bolt_metrology_EXPORTS)
        #define METROLOGY_API __declspec(dllexport)
    #else
        #define METROLOGY_API __declspec(dllimport)
    #endif
#else
    #define METROLOGY_API
#endif

namespace metrology {

struct METROLOGY_API MeasurementResult {
    bool valid = false;
    double diameterMm = 0.0;
    double lengthMm = 0.0;
    double scaleX = 0.0;
    double scaleY = 0.0;
    double perspectiveBias = 0.0;
    std::string errorMessage;
    
    // Diagnostic images (optional, useful for overlay)
    cv::Mat verticalDiagnostic;
    cv::Mat horizontalDiagnostic;
};

struct METROLOGY_API Config {
    int nRays = 100;
    double refShaftLengthMm = 47.0;
    double refShaftDiamMm = 15.92;
    double aspectRatioTol = 0.20;
    bool generateDiagnostics = true;
};

class METROLOGY_API MetrologyEngine {
public:
    MetrologyEngine(const Config& config = Config());
    
    /**
     * @brief Run the full inspection pipeline on an image.
     * @param image Input image (grayscale or BGR).
     * @return MeasurementResult containing metrics and status.
     */
    MeasurementResult inspect(const cv::Mat& image);

private:
    Config config_;
    std::vector<double> gaussianKernel_;
};

} // namespace metrology
