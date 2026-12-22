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

// Descriptor row i describes keypoints[i]; keep both in the same order.
struct SiftFeatures {
    std::vector<cv::KeyPoint> keypoints;
    cv::Mat descriptors;
};
// Extract positions and original 128-dimensional CV_32F descriptors together.
// An image without detected features produces empty containers.
SiftFeatures extract_sift_features(const cv::Mat& image);

SiftFeatures extract_rootsift_features(const cv::Mat& image, int max_keypoints = 500);
} // namespace image_search
