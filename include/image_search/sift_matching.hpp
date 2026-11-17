#pragma once
#include "image_search/sift_extract.hpp"
#include <vector>

namespace image_search {

    // Coordinates of one accepted correspondence, directed query -> candidate.
struct PointMatch {
    cv::Point2d query;
    cv::Point2d candidate;
};

// Find two nearest candidate descriptors per query and apply Lowe's test.
// Invalid rho or malformed feature data throws std::invalid_argument.
std::vector<PointMatch> match_sift(const SiftFeatures& query, const SiftFeatures& candidate, double rho = 0.8);

}
