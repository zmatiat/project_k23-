#pragma once

#include "image_search/ransac.hpp"

#include <optional>
#include <vector>

namespace image_search {

struct FixedPairMetrics {
    std::size_t match_count = 0;
    std::size_t ground_truth_match_count = 0;
    int final_inliers = 0;
    std::optional<double> ground_truth_match_fraction;
    std::optional<double> inlier_fraction;
    bool homography_valid = false;
    std::optional<double> corner_error;
    bool success = false;
    double match_ms = 0.0;
    double ransac_ms = 0.0;
};

struct FixedSplitMetrics {
    std::size_t pair_count = 0;
    std::size_t valid_homography_count = 0;
    std::size_t success_count = 0;
    double valid_homography_rate = 0.0;
    double success_rate = 0.0;
    std::optional<double> mean_ground_truth_match_fraction;
    std::optional<double> mean_inlier_fraction;
    std::optional<double> mean_corner_error;
};

FixedPairMetrics evaluate_fixed_pair(
    const std::vector<PointMatch>& matches,
    double match_ms,
    const RansacResult& ransac,
    double ransac_ms,
    const cv::Matx33d& ground_truth,
    cv::Size query_size,
    double tau);

FixedSplitMetrics summarize_fixed_pairs(
    const std::vector<FixedPairMetrics>& pairs);

} // namespace image_search
