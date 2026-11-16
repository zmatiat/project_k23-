#include "image_search/sift_matching.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace image_search {
namespace {

void validate_features(const SiftFeatures& features) {
    const auto& descriptors = features.descriptors;
    if (features.keypoints.size() != static_cast<std::size_t>(descriptors.rows)) {
        throw std::invalid_argument("Keypoints and descriptor rows must correspond");
    }
    if (descriptors.empty()) {
        return;
    }
    if (descriptors.dims != 2 || descriptors.type() != CV_32F ||
        descriptors.cols != 128 || !cv::checkRange(descriptors)) {
        throw std::invalid_argument("Expected finite CV_32F SIFT descriptors with 128 columns");
    }
    for (const auto& keypoint : features.keypoints) {
        if (!std::isfinite(keypoint.pt.x) || !std::isfinite(keypoint.pt.y)) {
            throw std::invalid_argument("Keypoint coordinates must be finite");
        }
    }
}

} // namespace

std::vector<PointMatch> match_sift(const SiftFeatures& query,
                                 const SiftFeatures& candidate,
                                 double rho) {
    if (!std::isfinite(rho) || rho <= 0.0 || rho >= 1.0) {
        throw std::invalid_argument("Lowe ratio rho must be between 0 and 1");
    }
    validate_features(query);
    validate_features(candidate);

    std::vector<PointMatch> matches;
    if (query.descriptors.empty() || candidate.descriptors.rows < 2) {
        return matches;
    }
    matches.reserve(query.descriptors.rows);

    for (int i = 0; i < query.descriptors.rows; ++i) {
        const float* query_descriptor = query.descriptors.ptr<float>(i);
        double best_squared = std::numeric_limits<double>::infinity();
        double second_squared = std::numeric_limits<double>::infinity();
        int best_index = -1;

        // Exhaustive search over original SIFT descriptors, not BoVW vectors.
        for (int j = 0; j < candidate.descriptors.rows; ++j) {
            const float* candidate_descriptor = candidate.descriptors.ptr<float>(j);
            double distance_squared = 0.0;
            for (int k = 0; k < 128; ++k) {
                const double diff = static_cast<double>(query_descriptor[k])
                                  - static_cast<double>(candidate_descriptor[k]);
                distance_squared += diff * diff;
            }

            if (distance_squared < best_squared) {
                second_squared = best_squared;
                best_squared = distance_squared;
                best_index = j;
            } else if (distance_squared < second_squared) {
                // A different descriptor row can tie with the nearest one.
                second_squared = distance_squared;
            }
        }

        // Squaring d1 < rho*d2 also squares rho. Strict comparison rejects ties.
        if (best_squared < rho * rho * second_squared) {
            matches.push_back({query.keypoints[i].pt,
                               candidate.keypoints[best_index].pt});
        }
    }
    return matches;
}

} // namespace image_search
