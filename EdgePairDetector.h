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

        int posIdx = -1, negIdx = -1;
        double maxPos = 0.0, maxNeg = 0.0;

        for (int i = 1; i < (int)gradient.size() - 1; ++i) {
            if (std::abs(gradient[i]) < magnitudeThreshold) continue;
            if (std::abs(gradient[i]) < std::abs(gradient[i-1]) || std::abs(gradient[i]) < std::abs(gradient[i+1])) continue;

            if (gradient[i] > maxPos) {
                maxPos = gradient[i];
                posIdx = i;
            } else if (gradient[i] < maxNeg) {
                maxNeg = gradient[i];
                negIdx = i;
            }
        }

        EdgePair result;
        if (posIdx != -1 && negIdx != -1 && std::abs(posIdx - negIdx) >= minGap) {
            result.firstIdx = std::min(posIdx, negIdx);
            result.secondIdx = std::max(posIdx, negIdx);
            result.valid = true;
        }

        return result;
    }

} // namespace EdgePairDetector

#endif // EDGE_PAIR_DETECTOR_H
