#include "MetrologyEngine.hpp"
#include "EdgePairDetector.h"
#include "FilterUtils.h"
#include "GeometryFit.h"
#include "HorizontalCaliper.h"
#include "MathUtils.h"
#include "VisualizationUtils.h"

#include <chrono>
#include <iostream>

namespace metrology {

struct CalibrationProfile {
  double scaleX; // mm per pixel (horizontal, for length)
  double scaleY; // mm per pixel (vertical, for diameter)
};

static CalibrationProfile detectCalibration(int origW, int origH) {
  // Industrial BMP camera: 5496x3672 (grayscale, wider FOV)
  if (origW >= 5000 && origH >= 3500) {
    return {0.069856, 0.063891};
  }
  // Reference JPEG camera: ~1600x1007 (default fallback)
  return {0.06684, 0.05763};
}

MetrologyEngine::MetrologyEngine(const Config &config) : config_(config) {
  gaussianKernel_.assign(MathUtils::DEFAULT_KERNEL,
                         MathUtils::DEFAULT_KERNEL +
                             MathUtils::DEFAULT_KERNEL_SIZE);
}

MeasurementResult MetrologyEngine::inspect(const cv::Mat &inputImage) {
  MeasurementResult result;
  cv::Mat img;

  // Convert to Grayscale
  if (inputImage.channels() == 3) {
    cv::cvtColor(inputImage, img, cv::COLOR_BGR2GRAY);
  } else {
    img = inputImage;
  }

  // Store original dimensions for camera profile detection
  const int origW = img.cols;
  const int origH = img.rows;

  // NORMALIZATION: Resize to 1280x800 for consistent parameter behavior.
  // Use INTER_LANCZOS4 for maximum edge preservation during downsampling.
  if (img.cols != 1280 || img.rows != 800) {
    cv::resize(img, img, cv::Size(1280, 800), 0, 0, cv::INTER_LANCZOS4);
  }

  // Select calibration profile based on source resolution
  CalibrationProfile calib;
  if (config_.calibScaleX > 0 && config_.calibScaleY > 0) {
    // User-provided override
    calib = {config_.calibScaleX, config_.calibScaleY};
  } else {
    calib = detectCalibration(origW, origH);
  }

  // -- Pipeline 1: Vertical Caliper (Shaft Diameter) --
  cv::Rect roiV(800, 100, 150, 600);
  std::vector<Eigen::Vector2d> topUnfiltered, bottomUnfiltered;

  double x_step = (double)roiV.width / (config_.nRays - 1);
  for (int i = 0; i < config_.nRays; ++i) {
    int x = static_cast<int>(std::round(roiV.x + i * x_step));
    cv::Point A(x, roiV.y);
    cv::Point B(x, roiV.y + roiV.height);

    auto profile = MathUtils::extractProfile(img, A, B);
    if (profile.size() < 40)
      continue;

    auto smoothed = MathUtils::gaussianSmooth1D(profile, gaussianKernel_);
    auto gradient = MathUtils::computeGradient(smoothed);
    auto pair =
        EdgePairDetector::findEdgePairs(gradient, 10.0, 20); // Strict Magnitude
    if (!pair.valid)
      continue;

    MathUtils::SubPixelResult resT, resB;
    if (config_.subpixelMethod == MathUtils::SubpixelMethod::ERF_MODEL) {
      resT = MathUtils::fitEdgeModelERF(profile, pair.firstIdx);
      resB = MathUtils::fitEdgeModelERF(profile, pair.secondIdx);
    } else {
      resT = MathUtils::parabolicInterpolate(gradient, pair.firstIdx);
      resB = MathUtils::parabolicInterpolate(gradient, pair.secondIdx);
    }

    if (!resT.valid || !resB.valid)
      continue;

    topUnfiltered.push_back({(double)x, roiV.y + resT.position});
    bottomUnfiltered.push_back({(double)x, roiV.y + resB.position});
  }

  auto topPoints = FilterUtils::applyConsistencyFilter(topUnfiltered);
  auto bottomPoints = FilterUtils::applyConsistencyFilter(bottomUnfiltered);

  double diameterPx = 0.0;
  bool vValid = false;
  if (topPoints.size() >= 20 && bottomPoints.size() >= 20) {
    GeometryFit::RANSACConfig cfg;
    cfg.inlierTol = 2.0;
    cfg.maxIterations = 500;
    auto resT = GeometryFit::fitLineRANSAC(topPoints, cfg);
    auto resB = GeometryFit::fitLineRANSAC(bottomPoints, cfg);
    if (resT.valid && resB.valid) {
      Eigen::Vector2d normalT(-resT.line.direction.y(),
                              resT.line.direction.x());
      diameterPx = std::abs(
          (resB.line.point - resT.line.point).dot(normalT.normalized()));
      vValid = true;
    }
  }

  // -- Pipeline 2: Horizontal Caliper (Shaft Length) --
  cv::Rect roiH(100, 350, 1080, 200);
  auto hResult = HorizontalCaliper::run(img, roiH, config_.nRays, config_.subpixelMethod);

  // -- ZERO-TRUST CALCULATION (resolution-adaptive) --
  result.scaleX = calib.scaleX;
  result.scaleY = calib.scaleY;

  std::cout << "length " << (47.0 / hResult.diameter) << " dia "
            << (15.92 / diameterPx) << '\n';
  result.lengthMm = hResult.valid ? (hResult.diameter * calib.scaleX) : 0.0;
  result.diameterMm = vValid ? (diameterPx * calib.scaleY) : 0.0;

  // STRICT INDUSTRIAL TOLERANCE (±0.20mm)
  bool lengthMatch =
      (std::abs(result.lengthMm - config_.refShaftLengthMm) <= 0.20);
  bool diamMatch =
      (std::abs(result.diameterMm - config_.refShaftDiamMm) <= 0.20);

  // Ratio Check (Bolt Geometric Signature)
  double ratio =
      (result.diameterMm > 0) ? (result.lengthMm / result.diameterMm) : 0;
  bool isBoltGeometry = (ratio > 2.5 && ratio < 3.2);

  result.valid =
      (hResult.valid && vValid && lengthMatch && diamMatch && isBoltGeometry);

  if (!result.valid) {
    if (!hResult.valid || !vValid) {
      result.errorMessage =
          "MEASUREMENT FAILURE: ROI detected insufficient edge pairs.";
    } else if (!isBoltGeometry) {
      result.errorMessage =
          "GEOMETRIC REJECT: Object ratio mismatch (Not a bolt profile).";
    } else {
      result.errorMessage = "METRIC REJECT: Dimensions out of tolerance.";
    }
  }

  return result;
}

} // namespace metrology
