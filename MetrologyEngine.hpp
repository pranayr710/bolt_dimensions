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
  double threadLengthMm = 0.0;
  double shankLengthMm = 0.0;
  double pilotLengthMm = 0.0;
  double headLengthMm = 0.0;
  double hexAfMm = 0.0;
  double headAngleDeg = 0.0;
  double scaleX = 0.0;
  double scaleY = 0.0;
  double perspectiveBias = 0.0;
  std::string errorMessage;

  cv::Mat verticalDiagnostic;
  cv::Mat horizontalDiagnostic;
};

struct METROLOGY_API Config {
  int nRays = 400;
  double refShaftLengthMm = 47.0;
  double refShaftDiamMm = 15.2;
  double refThreadLengthMm = 15.0;
  double refShankLengthMm = 31.0;
  double refHexAfMm = 22.0;
  double refHeadAngleDeg = 30.0;
  double aspectRatioTol = 0.50;
  bool generateDiagnostics = true;
  MathUtils::SubpixelMethod subpixelMethod = MathUtils::SubpixelMethod::ERF_MODEL;

  double calibScaleX = 0.0;
  double calibScaleY = 0.0;
};

class METROLOGY_API MetrologyEngine {
public:
  MetrologyEngine(const Config &config = Config());
  MeasurementResult inspect(const cv::Mat &image);

private:
  struct TransitionPoints {
    int p1, p2, p3, p4, p5, p6, p7;
    bool valid = false;
  };

  TransitionPoints detectTransitions(const cv::Mat &img);
  double detectSectionDiameter(const cv::Mat &img, const cv::Rect &roi, const std::vector<double>& kernel, bool useMax = false);
  double calculateHeadAngle(int pStart, int pEnd);
  
  Config config_;
  std::vector<double> gaussianKernel_;
};

} // namespace metrology
