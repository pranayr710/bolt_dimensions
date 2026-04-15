#ifndef EDGE_PAIR_DETECTOR_H
#define EDGE_PAIR_DETECTOR_H

#include <vector>
#include <algorithm>
#include <cmath>

namespace EdgePairDetector {

    struct EdgePair {
        int firstIdx = -1;
        int secondIdx = -1;
        bool valid = false;
    };

    inline EdgePair findEdgePairs(
        const std::vector<double>& gradient,
        double magnitudeThreshold = 10.0,
        int minGap = 20
    ) {
        if (gradient.size() < static_cast<size_t>(minGap)) return {};

        int firstIdx = -1;
        double maxMag1 = 0.0;
        double firstGradVal = 0.0;

        // 1. Find the FIRST strongest peak
        for (int i = 1; i < (int)gradient.size() - 1; ++i) {
            double absVal = std::abs(gradient[i]);
            if (absVal > std::abs(gradient[i - 1]) && absVal > std::abs(gradient[i + 1])) {
                if (absVal > magnitudeThreshold && absVal > maxMag1) {
                    maxMag1 = absVal;
                    firstIdx = i;
                    firstGradVal = gradient[i];
                }
            }
        }

        if (firstIdx == -1) return {};

        // 2. Search for the SECOND strongest peak AFTER the first one with OPPOSITE polarity
        int secondIdx = -1;
        double maxMag2 = 0.0;
        int searchStart = firstIdx + minGap;

        for (int i = searchStart; i < (int)gradient.size() - 1; ++i) {
            double absVal = std::abs(gradient[i]);
            // POLARITY CHECK: gradient[i] must have opposite sign of firstGradVal
            if (gradient[i] * firstGradVal >= 0) continue; 

            if (absVal > std::abs(gradient[i - 1]) && absVal > std::abs(gradient[i + 1])) {
                if (absVal > magnitudeThreshold && absVal > maxMag2) {
                    maxMag2 = absVal;
                    secondIdx = i;
                }
            }
        }

        EdgePair result;
        if (secondIdx != -1) {
            result.firstIdx = firstIdx;
            result.secondIdx = secondIdx;
            result.valid = true;
        }

        return result;
    }

} // namespace EdgePairDetector

#endif // EDGE_PAIR_DETECTOR_H
