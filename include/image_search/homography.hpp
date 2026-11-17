#pragma once

#include "image_search/sift_matching.hpp"
#include <opencv2/core.hpp>
#include <optional>
#include <vector>

namespace image_search {

struct NormalizedPoints {
    std::vector<cv::Point2d> points;
    cv::Matx33d transform; // Maps original coordinates to normalized coordinates.
};

// Center the points and make their mean Euclidean distance sqrt(2).
// Empty, non-finite or numerically collapsed inputs return nullopt.
std::optional<NormalizedPoints> normalize_points(const std::vector<cv::Point2d>& points);

// Estimate H such that candidate_point ~ H * query_point.
// Accepts at least four matches, including larger sets for refit.
// Returns nullopt for degenerate data or an invalid homography.
std::optional<cv::Matx33d> estimate_homography_dlt(const std::vector<PointMatch>& matches);

// True if the four matches cannot reliably define a homography.
bool is_degenerate_sample(const std::vector<PointMatch>& matches);
}
