#pragma once

#include <Eigen/Dense>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

#if defined(_WIN32)
#if defined(bolt_metrology_EXPORTS)
#define METROLOGY_API __declspec(dllexport)
#else
#define METROLOGY_API __declspec(dllimport)
#endif
#else
#define METROLOGY_API
#endif

#include "MathUtils.h"
namespace metrology {

struct METROLOGY_API MeasurementResult {
  bool valid = false;
  double diameterMm = 0.0;
  double lengthMm = 0.0;
  double hexAfMm = 0.0;
  double shoulderDiamMm = 0.0;
  double shoulderLengthMm = 0.0;
  double headAngleDeg = 0.0;
  double threadLengthMm = 0.0;
  double shankLengthMm = 0.0;
 
   double scaleX = 0.0;
  double scaleY = 0.0;
  double perspectiveBias = 0.0;
  std::string errorMessage;

  // Diagnostic images (optional, useful for overlay)
  cv::Mat verticalDiagnostic;
  cv::Mat horizontalDiagnostic;
  cv::Mat hexDiagnostic;
  cv::Mat shoulderDiagnostic;
  cv::Rect hexDiagnosticROI;
  cv::Rect shoulderDiagnosticROI;
};

struct METROLOGY_API Config {
  int nRays = 400;
  double refShaftLengthMm = 47.0;
  double refShaftDiamMm = 15.92;
  double refHexAfMm = 22.0;
  double refShoulderDiamMm = 21.50; // Nominal shoulder Ø
  double aspectRatioTol = 0.20;
  bool generateDiagnostics = true;
  MathUtils::SubpixelMethod subpixelMethod = MathUtils::SubpixelMethod::ERF_MODEL;

  // Calibration overrides (mm/px at 1280x800 processing resolution).
  // Set to 0.0 for auto-detection based on source image resolution.
  double calibScaleX = 0.0;
  double calibScaleY = 0.0;
};

class METROLOGY_API MetrologyEngine {
public:
  MetrologyEngine(const Config &config = Config());

  /**
   * @brief Run the full inspection pipeline on an image.
   * @param image Input image (grayscale or BGR).
   * @return MeasurementResult containing metrics and status.
   */
  MeasurementResult inspect(const cv::Mat &image);

private:
  Config config_;
  std::vector<double> gaussianKernel_;
};

} // namespace metrology
