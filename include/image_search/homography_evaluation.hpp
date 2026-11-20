#pragma once

#include <opencv2/core.hpp>
#include <optional>

namespace image_search {

std::optional<cv::Matx33d> read_ground_truth_homography(
    const char* homography_file);

double project_corner_error(
    const cv::Matx33d& estimated,
    const cv::Matx33d& ground_truth,
    int image_width,
    int image_height,
    bool& finite);

} // namespace image_search
