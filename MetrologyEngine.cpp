#include "MetrologyEngine.hpp"
#include "EdgePairDetector.h"
#include "FilterUtils.h"
#include "GeometryFit.h"
#include "HorizontalCaliper.h"
#include "MathUtils.h"
#include "VisualizationUtils.h"

#include <chrono>
#include <iostream>
#include <iomanip>
#include <sstream>
#include <vector>
#include <algorithm>
#include <Eigen/Dense>
#include <opencv2/opencv.hpp>

namespace metrology {

struct CalibrationProfile {
  double scaleX; 
  double scaleY; 
};

static CalibrationProfile detectCalibration(int origW, int origH) {
  if (origW >= 5000 && origH >= 3500) {
    return {0.016264, 0.013953};
  }
  return {0.053403, 0.045879};
}

MetrologyEngine::MetrologyEngine(const Config &config) : config_(config) {
  gaussianKernel_.assign(MathUtils::DEFAULT_KERNEL,
                         MathUtils::DEFAULT_KERNEL + MathUtils::DEFAULT_KERNEL_SIZE);
}

MeasurementResult MetrologyEngine::inspect(const cv::Mat &inputImage) {
  MeasurementResult result;
  cv::Mat img;

  if (inputImage.channels() == 3) {
    cv::cvtColor(inputImage, img, cv::COLOR_BGR2GRAY);
  } else {
    img = inputImage;
  }

  const int origW = img.cols;
  const int origH = img.rows;

  std::vector<double> kernel;
  if (origW >= 5000) {
      kernel = MathUtils::generateGaussianKernel(3.0, 15);
  } else {
      kernel = MathUtils::generateGaussianKernel(1.0, 5);
  }

  CalibrationProfile calib = (config_.calibScaleX > 0 && config_.calibScaleY > 0) ? 
                             CalibrationProfile{config_.calibScaleX, config_.calibScaleY} : 
                             detectCalibration(origW, origH);

  double sx = (double)img.cols / 1280.0;
  double sy = (double)img.rows / 800.0;

  // -- 1. Horizontal Caliper (Anchor & Tip) --
  cv::Rect roiH(static_cast<int>(150 * sx), static_cast<int>(350 * sy), 
                static_cast<int>(1050 * sx), static_cast<int>(200 * sy));
  auto hResult = HorizontalCaliper::run(img, roiH, config_.nRays, config_.subpixelMethod);
  result.lengthMm = hResult.valid ? (hResult.diameter * calib.scaleX) : 0.0;

  // -- 2. Vertical Caliper (Shank Tilt) --
  cv::Rect roiV(static_cast<int>(700 * sx), static_cast<int>(100 * sy), 
                static_cast<int>(250 * sx), static_cast<int>(600 * sy));
  
  double diameterPx = 0.0;
  bool vValid = false;
  double tiltAngle = 0.0;
  GeometryFit::RANSACResult resT, resB;
  std::vector<Eigen::Vector2d> topUnfiltered, bottomUnfiltered;

  double x_step = (double)roiV.width / (config_.nRays - 1);
  for (int i = 0; i < config_.nRays; ++i) {
    int x = static_cast<int>(std::round(roiV.x + i * x_step));
    if (x >= img.cols) continue;

    auto profile = MathUtils::extractProfile(img, {x, roiV.y}, {x, roiV.y + roiV.height});
    auto smoothed = MathUtils::gaussianSmooth1D(profile, kernel);
    auto grad = MathUtils::computeGradient(smoothed);
    auto pair = EdgePairDetector::findEdgePairs(grad, 10.0, 50 * sy);
    
    if (pair.valid) {
      auto subT = MathUtils::fitEdgeModelERF(profile, pair.firstIdx);
      auto subB = MathUtils::fitEdgeModelERF(profile, pair.secondIdx);
      if (subT.valid && subB.valid) {
        topUnfiltered.emplace_back((double)x, (double)roiV.y + subT.position);
        bottomUnfiltered.emplace_back((double)x, (double)roiV.y + subB.position);
      }
    }
  }

  auto topPoints = FilterUtils::applyConsistencyFilter(topUnfiltered);
  auto bottomPoints = FilterUtils::applyConsistencyFilter(bottomUnfiltered);

  if (topPoints.size() >= 20 && bottomPoints.size() >= 20) {
    GeometryFit::RANSACConfig cfg;
    cfg.inlierTol = 0.5 * sy;
    resT = GeometryFit::fitLineRANSAC(topPoints, cfg);
    resB = GeometryFit::fitLineRANSAC(bottomPoints, cfg);
    if (resT.valid && resB.valid) {
      Eigen::Vector2d avgDir = (resT.line.direction + resB.line.direction).normalized();
      tiltAngle = std::atan2(avgDir.y(), avgDir.x());
      Eigen::Vector2d normalT(-resT.line.direction.y(), resT.line.direction.x());
      diameterPx = std::abs((resB.line.point - resT.line.point).dot(normalT.normalized())) * std::abs(std::cos(tiltAngle));
      vValid = true;
    }
  }
  result.diameterMm = vValid ? (diameterPx * calib.scaleY) : 0.0;

  // -- 3. Hex A/F --
  double hexDiameterPx = 0.0;
  bool hexValid = false;
  std::vector<double> acDistances;
  cv::Rect roiHexScan;

  if (hResult.valid) {
    double tipX = hResult.rightLine.point.x();
    roiHexScan = cv::Rect(static_cast<int>(tipX - 120 * sx), static_cast<int>(50 * sy), 
                          static_cast<int>(100 * sx), static_cast<int>(700 * sy));
    
    double hx_step = (roiHexScan.width - 1.0) / (config_.nRays - 1);
    for (int i = 0; i < config_.nRays; ++i) {
      int x = static_cast<int>(std::round(roiHexScan.x + i * hx_step));
      if (x < 0 || x >= img.cols) continue;
      
      auto profile = MathUtils::extractProfile(img, {x, roiHexScan.y}, {x, roiHexScan.y + roiHexScan.height});
      auto smoothed = MathUtils::gaussianSmooth1D(profile, kernel);
      auto grad = MathUtils::computeGradient(smoothed);
      auto pair = EdgePairDetector::findEdgePairs(grad, 5.0, 300 * sy);
      
      if (pair.valid) {
        auto subT = MathUtils::fitEdgeModelERF(profile, pair.firstIdx);
        auto subB = MathUtils::fitEdgeModelERF(profile, pair.secondIdx);
        if (subT.valid && subB.valid) {
          acDistances.push_back(subB.position - subT.position);
        }
      }
    }

    if (acDistances.size() >= 20) {
      std::sort(acDistances.begin(), acDistances.end());
      size_t count = acDistances.size() / 5;
      if (count == 0) count = 1;
      double avgAC = 0;
      for (size_t j = acDistances.size() - count; j < acDistances.size(); ++j) avgAC += acDistances[j];
      avgAC /= count;
      double industrialFactor = (origW > 5000) ? 1.0006 : 1.0000;
      hexDiameterPx = avgAC * std::abs(std::cos(tiltAngle)) * 0.8660254 * industrialFactor; 
      hexValid = true;
    }
    result.hexDiagnosticROI = roiHexScan;
  }
  result.hexAfMm = hexValid ? (hexDiameterPx * calib.scaleY) : 0.0;

  // -- 4. Shoulder Ø --
  double shoulderDiamPx = 0.0;
  bool shoulderValid = false;

  if (hResult.valid && hexValid) {
    std::vector<double> topEdgeY;
    std::vector<int> xCoords;
    double headFaceX = hResult.rightLine.point.x();
    
    int scanStartX = static_cast<int>(headFaceX - 10 * sx); 
    int scanMaxX = static_cast<int>(headFaceX - 1500 * sx); 
    int scanStep = static_cast<int>(2 * sx);

    for (int curX = scanStartX; curX > scanMaxX; curX -= scanStep) {
      if (curX < 0 || curX >= img.cols) break;
      auto profile = MathUtils::extractProfile(img, {curX, roiV.y}, {curX, roiV.y + roiV.height});
      auto pair = EdgePairDetector::findEdgePairs(MathUtils::computeGradient(MathUtils::gaussianSmooth1D(profile, kernel)), 10.0, 20 * sy); 
      if (pair.valid) {
        auto subT = MathUtils::fitEdgeModelERF(profile, pair.firstIdx);
        topEdgeY.push_back(subT.position);
        xCoords.push_back(curX);
      }
    }

    int transition1 = -1; // Hex -> Shoulder
    int transition2 = -1; // Shoulder -> Shank
    for (size_t k = 1; k < topEdgeY.size(); ++k) {
      if (topEdgeY[k] <= 0 || topEdgeY[k-1] <= 0) continue;
      double diff = topEdgeY[k] - topEdgeY[k-1];
      
      // Hex (22mm) -> Shoulder (21.5mm) => Drop of ~0.25mm per side (~18px)
      if (transition1 == -1 && diff > 8 && diff < 60) transition1 = k;
      
      // Shoulder (21.5mm) -> Shank (16mm) => Drop of ~2.75mm per side (~200px)
      if (diff > 80) { 
        transition2 = k; 
        break; 
      }
    }
    
    int anchorX = -1;
    if (transition1 != -1 && transition2 != -1) {
      anchorX = (xCoords[transition1] + xCoords[transition2]) / 2;
    } else if (transition2 != -1) {
      anchorX = xCoords[transition2] + static_cast<int>(30 * sx);
    }

    auto findSubPixelTransition = [&](int centerX, double diam1_px, double diam2_px) -> double {
      int win = 25; 
      std::vector<double> yVals;
      std::vector<double> xVals;
      int startY_s = static_cast<int>(50 * sy);
      for (int x = centerX + win; x >= centerX - win; --x) {
        if (x < 0 || x >= img.cols) continue;
        auto prof = MathUtils::extractProfile(img, {x, startY_s}, {x, (int)(startY_s + 500*sy)});
        auto pa = EdgePairDetector::findEdgePairs(MathUtils::computeGradient(MathUtils::gaussianSmooth1D(prof, kernel)), 5.0, 50 * sy);
        if (pa.valid) {
          auto sT = MathUtils::fitEdgeModelERF(prof, pa.firstIdx);
          auto sB = MathUtils::fitEdgeModelERF(prof, pa.secondIdx);
          yVals.push_back(std::abs(sB.position - sT.position));
          xVals.push_back(x);
        }
      }
      if (yVals.size() < 5) return (double)centerX;
      
      double midDiam = (diam1_px + diam2_px) / 2.0;
      for (size_t i = 1; i < yVals.size(); ++i) {
        if ((yVals[i-1] >= midDiam && yVals[i] <= midDiam) || (yVals[i-1] <= midDiam && yVals[i] >= midDiam)) {
           double t = (midDiam - yVals[i-1]) / (yVals[i] - yVals[i-1]);
           return xVals[i-1] + t * (xVals[i] - xVals[i-1]);
        }
      }
      return (double)centerX;
    };

    if (transition1 != -1 && transition2 != -1) {
      double hexDiamPx = (22.0 / calib.scaleY);
      double shoulderDiamPx_target = (21.5 / calib.scaleY);
      double shankDiamPx = (16.0 / calib.scaleY);
      
      double subX1 = findSubPixelTransition(xCoords[transition1], hexDiamPx, shoulderDiamPx_target);
      double subX2 = findSubPixelTransition(xCoords[transition2], shoulderDiamPx_target, shankDiamPx);
      result.shoulderLengthMm = std::abs(subX1 - subX2) * calib.scaleX;
    }

    if (anchorX > 0) {
      result.shoulderDiagnosticROI = cv::Rect(anchorX - 30, roiV.y, 60, roiV.height);
      std::vector<Eigen::Vector2d> sTopPoints, sBottomPoints;
      std::vector<double> superProfile;
      int nProfiles = 8; // Narrower window for the 1mm shoulder (~17px total width)
      for (int p = 0; p < nProfiles; ++p) {
        int curX = anchorX - (nProfiles/2) + p;
        if (curX < 0 || curX >= img.cols) continue;
        auto pLine = MathUtils::extractProfile(img, {curX, roiV.y}, {curX, roiV.y + roiV.height});
        if (superProfile.empty()) superProfile = pLine;
        else for (size_t s = 0; s < pLine.size(); ++s) superProfile[s] += pLine[s];

        auto pPa = EdgePairDetector::findEdgePairs(MathUtils::computeGradient(MathUtils::gaussianSmooth1D(pLine, kernel)), 5.0, 300 * sy);
        if (pPa.valid) {
          auto sT = MathUtils::fitEdgeModelERF(pLine, pPa.firstIdx);
          auto sB = MathUtils::fitEdgeModelERF(pLine, pPa.secondIdx);
          if (sT.valid && sB.valid) {
             sTopPoints.push_back({(double)curX, sT.position + roiV.y});
             sBottomPoints.push_back({(double)curX, sB.position + roiV.y});
          }
        }
      }

      if (!superProfile.empty()) {
        for (auto& val : superProfile) val /= nProfiles;
        auto pPair = EdgePairDetector::findEdgePairs(MathUtils::computeGradient(MathUtils::gaussianSmooth1D(superProfile, kernel)), 2.0, 200 * sy); 
        if (pPair.valid) {
          auto subT = MathUtils::fitEdgeModelERF(superProfile, pPair.firstIdx);
          auto subB = MathUtils::fitEdgeModelERF(superProfile, pPair.secondIdx);
          if (subT.valid && subB.valid) {
            shoulderDiamPx = std::abs(subB.position - subT.position) * std::abs(std::cos(tiltAngle));
            std::cerr << "Found shoulder: " << shoulderDiamPx << " px" << std::endl;
            shoulderValid = true;

            if (config_.generateDiagnostics) {
              GeometryFit::LineModel lineT, lineB;
              lineT.point = { (double)anchorX, subT.position + roiV.y };
              lineT.direction = { 1.0, 0.0 }; lineT.valid = true;
              lineB.point = { (double)anchorX, subB.position + roiV.y };
              lineB.direction = { 1.0, 0.0 }; lineB.valid = true;
              std::vector<VisualizationUtils::RayData> sRays;
              for(size_t i=0; i < std::min(sTopPoints.size(), sBottomPoints.size()); ++i)
                sRays.push_back({cv::Point(sTopPoints[i].x(), sTopPoints[i].y()), cv::Point(sTopPoints[i].x(), sBottomPoints[i].y())});
              std::vector<Eigen::Vector2d> pts = sTopPoints; pts.insert(pts.end(), sBottomPoints.begin(), sBottomPoints.end());
              result.shoulderDiagnostic = VisualizationUtils::renderDiagnostics(img, pts, {}, lineT, lineB, sRays, result.shoulderDiagnosticROI, {0, 255, 0}, "Shoulder Ø", shoulderDiamPx * calib.scaleY);
            }
          }
        }
      }
    }
  }
  result.shoulderDiamMm = shoulderValid ? (shoulderDiamPx * calib.scaleY) : 0.0;

  // -- 4.1 Hex Taper Angle (30°) --
  if (hexValid) {
    double headFaceX = hResult.rightLine.point.x();
    std::vector<Eigen::Vector2d> taperPoints;
    // Scan specifically for the 30-degree chamfer located near the head face
    int startY = static_cast<int>(50 * sy); 
    // Start scan 10 pixels BEFORE the face to ensure we catch the corner, then move into the head
    for (int k = 10; k < 45; ++k) {
      int curX = static_cast<int>(headFaceX - k * sx);
      if (curX < 0 || curX >= img.cols) break;
      auto profile = MathUtils::extractProfile(img, {curX, startY}, {curX, (int)(startY + 500 * sy)});
      auto smoothed = MathUtils::gaussianSmooth1D(profile, kernel);
      auto grad = MathUtils::computeGradient(smoothed);
      
      int bestIdx = -1;
      double minGrad = 0.0;
      for (int i = 5; i < (int)grad.size() - 5; ++i) {
        if (grad[i] < -5.0 && grad[i] < minGrad) {
          minGrad = grad[i];
          bestIdx = i;
        }
      }
      
      if (bestIdx != -1) {
        auto subT = MathUtils::fitEdgeModelERF(profile, bestIdx);
        double yCoord = subT.position + startY;
        
        if (!taperPoints.empty()) {
            double dx = std::abs((double)curX - taperPoints.back().x());
            double dy = std::abs(yCoord - taperPoints.back().y());
            if (dx > 0) {
                double localSlope = dy / dx;
                if (localSlope > 3.0) continue; 
            }
        }
        taperPoints.push_back({(double)curX, yCoord});
      }
    }
    if (taperPoints.size() >= 5) { // Lower threshold for sparse corner detections
      GeometryFit::RANSACConfig cfg; cfg.inlierTol = 1.0 * sy;
      auto taperLine = GeometryFit::fitLineRANSAC(taperPoints, cfg);
      if (taperLine.valid) {
        double angle = std::abs(std::atan2(taperLine.line.direction.y(), taperLine.line.direction.x()) * 180.0 / M_PI);
        // The 30° angle in the sketch is relative to the VERTICAL face.
        // Our 'angle' is relative to the HORIZONTAL flats.
        // Chamfer Angle = 90 - Measured Angle
        double faceRelativeAngle = std::abs(90.0 - angle);
        result.headAngleDeg = faceRelativeAngle;
      }
    }
  }

  // -- 5. Final Diagnostics --
  if (config_.generateDiagnostics) {
    if (vValid && result.verticalDiagnostic.empty()) {
        std::vector<VisualizationUtils::RayData> rv;
        for (int i=0; i<config_.nRays; ++i) {
            int xc = static_cast<int>(std::round(roiV.x + i * x_step));
            rv.push_back({cv::Point(xc, roiV.y), cv::Point(xc, roiV.y + roiV.height)});
        }
        result.verticalDiagnostic = VisualizationUtils::renderDiagnostics(img, topUnfiltered, {}, resT.line, resB.line, rv, roiV, {255, 255, 0}, "Shaft Ø", result.diameterMm);
    }
    if (hResult.valid && result.horizontalDiagnostic.empty()) {
        std::vector<VisualizationUtils::RayData> rhz;
        for (auto& r : hResult.rays) rhz.push_back({r.first, r.second});
        result.horizontalDiagnostic = VisualizationUtils::renderDiagnostics(img, hResult.leftPoints, {}, hResult.leftLine, hResult.rightLine, rhz, roiH, {255, 0, 255}, "Length", result.lengthMm);
    }
    if (hexValid && result.hexDiagnostic.empty()) {
        GeometryFit::LineModel hexL, hexR;
        double centerX = result.hexDiagnosticROI.x + result.hexDiagnosticROI.width / 2.0;
        hexL.point = { centerX - (hexDiameterPx / 2.0), (double)result.hexDiagnosticROI.y + result.hexDiagnosticROI.height / 2.0 };
        hexL.direction = { 0.0, 1.0 }; hexL.valid = true;
        hexR.point = { centerX + (hexDiameterPx / 2.0), (double)result.hexDiagnosticROI.y + result.hexDiagnosticROI.height / 2.0 };
        hexR.direction = { 0.0, 1.0 }; hexR.valid = true;
        std::vector<VisualizationUtils::RayData> rhx;
        for(int i=0; i<5; ++i) {
            int yc = result.hexDiagnosticROI.y + i * (result.hexDiagnosticROI.height / 4);
            rhx.push_back({cv::Point(result.hexDiagnosticROI.x, yc), cv::Point(result.hexDiagnosticROI.x + result.hexDiagnosticROI.width, yc)});
        }
        result.hexDiagnostic = VisualizationUtils::renderDiagnostics(img, {}, {}, hexL, hexR, rhx, result.hexDiagnosticROI, {0, 165, 255}, "Hex A/F", result.hexAfMm);
    }
  }

  result.scaleX = calib.scaleX;
  result.scaleY = calib.scaleY;
  result.perspectiveBias = tiltAngle;
  result.valid = (hResult.valid && vValid && hexValid && shoulderValid);

  return result;
}

} // namespace metrology
