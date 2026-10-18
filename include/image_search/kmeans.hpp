#pragma once

#include <opencv2/core.hpp>

namespace image_search {

// Trains a k-means model on the given descriptors and returns the cluster centers (vocabulary).
cv::Mat train_kmeans(const cv::Mat& descriptors, int K, unsigned int seed, int max_iters = 100);

} // namespace image_search