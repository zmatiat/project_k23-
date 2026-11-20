#pragma once

#include "image_search/sift_extract.hpp"
#include <filesystem>
#include <string>

namespace image_search {

// Use collection-qualified IDs, for example "hpatches/v_bird/1" or
// "mirflickr/im123.jpg", to distinguish images from different datasets.
struct CachedSiftFeatures {
    std::string image_id;
    cv::Size image_size;
    SiftFeatures features;
};

// Save all original features, preserving descriptor-row/keypoint order.
// A .yml.gz suffix enables compression. The parent directory must exist.
// Both functions throw std::runtime_error on invalid data or I/O failure.
void save_sift_features(const std::filesystem::path& path, const CachedSiftFeatures& entry);

CachedSiftFeatures load_sift_features(const std::filesystem::path& path);

} // namespace image_search
