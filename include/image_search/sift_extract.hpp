// include/image_search/sift_extract.hpp
#pragma once

#include <filesystem>
#include <vector>
#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>

namespace image_search {

// loads an image to grayscale 
cv::Mat load_image(const std::filesystem::path& path);

// extracts SIFT descriptors. Returns an empty Mat if no descriptors are found.
cv::Mat extract_sift(const cv::Mat& image);

} // namespace image_search