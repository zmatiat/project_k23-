#pragma once
#include "image_search/sift_extract.hpp"
#include <cstddef>
#include <vector>

namespace image_search {

    // Coordinates of one accepted correspondence, directed query -> candidate.
struct PointMatch {
    cv::Point2d query;
    cv::Point2d candidate;
    std::size_t query_index = 0;
    std::size_t candidate_index = 0;
};

// Find two nearest candidate descriptors per query and apply Lowe's test.
// Invalid rho or malformed feature data throws std::invalid_argument.
std::vector<PointMatch> match_sift(const SiftFeatures& query, const SiftFeatures& candidate, double rho = 0.8);

}
