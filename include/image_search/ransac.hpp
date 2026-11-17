#pragma once
#include "image_search/homography.hpp"
#include <opencv2/core.hpp>
#include <vector>
#include <random>

namespace image_search {

struct RansacResult {
    bool success = false;
    cv::Matx33d H;                  //final homography (after refit)
    int inliers_count = 0;          // The number of final inliers
    double median_error = -1.0;     // The median error of the inliers
    std::vector<PointMatch> inlier_matches; // The matches that were considered inliers
};

RansacResult run_ransac(
    const std::vector<PointMatch>& all_matches,
    double tau,             //error threshold (default 3.0)
    int max_iterations,     // T_max (default 2000)
    double confidence,      // p (default 0.99)
    bool adaptive,          // Whether to adapt the number of iterations (default true)
    unsigned int seed = 1
);

} // namespace image_search