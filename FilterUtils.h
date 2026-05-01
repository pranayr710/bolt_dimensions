#ifndef FILTER_UTILS_H
#define FILTER_UTILS_H

#include <vector>
#include <numeric>
#include <algorithm>
#include <cmath>
#include <Eigen/Dense>
#include "MathUtils.h"

namespace FilterUtils {

    struct RayValidationResult {
        bool valid;
        double confidence;
        std::string reason;
    };

    /**
     * @brief Module 2: Ray-Level Filtering
     * Rejects rays with multiple peaks, non-dominant peaks, or unstable deltas.
     */
    inline RayValidationResult validateRay(
        const std::vector<double>& gradient,
        int peakIndex,
        const MathUtils::SubPixelResult& subpixel,
        double gradientThreshold = 10.0
    ) {
        if (gradient.empty() || peakIndex < 0) {
            return {false, 0.0, "Empty gradient or invalid peak"};
        }

        double maxGrad = std::abs(gradient[peakIndex]);
        if (maxGrad < gradientThreshold) {
            return {false, 0.0, "Gradient too weak (" + std::to_string(maxGrad) + ")"};
        }

        // 1. Dominant Peak & Multi-Edge Check
        // Only count peaks that are close to the main peak as 'competitors'
        int nearEdges = 0;
        int totalEdges = 0;
        double competingMaxGrad = 0.0;
        const int NEAR_RANGE = 20;

        for (int i = 1; i < (int)gradient.size() - 1; ++i) {
            if (std::abs(gradient[i]) > std::abs(gradient[i-1]) && 
                std::abs(gradient[i]) > std::abs(gradient[i+1])) {
                
                double val = std::abs(gradient[i]);
                if (val > gradientThreshold) {
                    totalEdges++;
                    if (std::abs(i - peakIndex) < NEAR_RANGE) {
                        nearEdges++;
                        if (i != peakIndex && val > competingMaxGrad) {
                            competingMaxGrad = val;
                        }
                    }
                }
            }
        }

        if (competingMaxGrad > 0.6 * maxGrad) { // Slightly more lenient 60% instead of 50%
            return {false, 0.5, "Peak not dominant locally (competing peak: " + std::to_string(competingMaxGrad) + ")"};
        }

        // 3. Delta Validation
        if (std::abs(subpixel.delta) > 0.48) {
            return {false, 0.1, "Delta too close to pixel boundary (" + std::to_string(subpixel.delta) + ")"}; 
        }

        return {true, 1.0, ""};
    }

    /**
     * @brief Module 3: Consistency Filter
     * Rejects points far from the median X value using 3-sigma adaptive threshold.
     */
    inline std::vector<Eigen::Vector2d> applyConsistencyFilter(
        const std::vector<Eigen::Vector2d>& points,
        double minSigma = 1.0
    ) {
        if (points.size() < 5) return points;

        std::vector<double> xValues;
        for (const auto& p : points) xValues.push_back(p.x());
        
        std::vector<double> sortedX = xValues;
        std::sort(sortedX.begin(), sortedX.end());
        double medianX = sortedX[sortedX.size() / 2];

        double sumSq = 0.0;
        for (double x : xValues) sumSq += (x - medianX) * (x - medianX);
        double stdDev = std::sqrt(sumSq / points.size());

        double threshold = std::max(minSigma, 3.0 * stdDev);
        
        std::vector<Eigen::Vector2d> filtered;
        for (const auto& p : points) {
            if (std::abs(p.x() - medianX) <= threshold) {
                filtered.push_back(p);
            }
        }
        return filtered;
    }

} // namespace FilterUtils

#endif // FILTER_UTILS_H
