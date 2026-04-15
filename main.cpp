#include "MetrologyEngine.hpp"
#include <chrono>
#include <iomanip>
#include <iostream>
#include <opencv2/opencv.hpp>

/**
 * @brief Loads an image from path.
 */
cv::Mat loadImage(const std::string &path) {
  cv::Mat img = cv::imread(path, cv::IMREAD_GRAYSCALE);
  return img;
}

int main(int argc, char **argv) {
  bool jsonOutput = false;
  std::string imgPath = "";

  // Parse arguments
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--json") {
      jsonOutput = true;
    } else if (imgPath == "") {
      imgPath = arg;
    }
  }

  if (imgPath == "") {
    if (jsonOutput) {
      std::cout << "{\"valid\": false, \"errorMessage\": \"No image path "
                   "provided\"}\n";
    } else {
      std::cerr << "[ERROR] No image path provided.\n";
    }
    return 1;
  }
  cv::Mat img = loadImage(imgPath);
  if (img.empty()) {
    if (jsonOutput) {
      std::cout
          << "{\"valid\": false, \"errorMessage\": \"Failed to load image: "
          << imgPath << "\"}\n";
    } else {
      std::cerr << "[ERROR] Failed to load image: " << imgPath << "\n";
    }
    return 1;
  }

  metrology::Config config;
  metrology::MetrologyEngine engine(config);

  auto t_start = std::chrono::high_resolution_clock::now();
  auto result = engine.inspect(img);
  auto t_end = std::chrono::high_resolution_clock::now();
  double ms =
      std::chrono::duration<double, std::milli>(t_end - t_start).count();

  if (jsonOutput) {
    // Output a single line of clean JSON
    std::cout << "{\"valid\": " << (result.valid ? "true" : "false")
              << ", \"length_mm\": " << std::fixed << std::setprecision(4)
              << result.lengthMm << ", \"diameter_mm\": " << result.diameterMm
              << ", \"scale_x\": " << result.scaleX
              << ", \"scale_y\": " << result.scaleY
              << ", \"perspective_bias\": " << result.perspectiveBias
              << ", \"errorMessage\": \"" << result.errorMessage << "\"}\n";
  } else {
    std::cout
        << "\n[RESULT] ============= INDUSTRIAL MEASUREMENT =============\n";
    if (result.valid) {
      std::cout << "[RESULT] Horizontal Length : " << std::fixed
                << std::setprecision(2) << result.lengthMm << " mm\n";
      std::cout << "[RESULT] Vertical Diameter : " << std::fixed
                << std::setprecision(2) << result.diameterMm << " mm\n";
      std::cout << "[RESULT] Scale X (length)  : " << std::fixed
                << std::setprecision(5) << result.scaleX << " mm/px\n";
      std::cout << "[RESULT] Scale Y (diam)    : " << std::fixed
                << std::setprecision(5) << result.scaleY << " mm/px\n";
    } else {
      std::cout << "[ERROR] " << result.errorMessage << "\n";
    }
    std::cout << "[RESULT] =============================================\n";
    std::cout << "[INFO] Pipeline time: " << ms << " ms\n";
  }

  // Save diagnostic images if they were generated
  if (!result.verticalDiagnostic.empty()) {
    cv::imwrite("vertical_diag.png", result.verticalDiagnostic);
    std::cout << "[INFO] Saved vertical diagnostic to: vertical_diag.png\n";
  }
  if (!result.horizontalDiagnostic.empty()) {
    cv::imwrite("horizontal_diag.png", result.horizontalDiagnostic);
    std::cout << "[INFO] Saved horizontal diagnostic to: horizontal_diag.png\n";
  }

  return 0;
}
