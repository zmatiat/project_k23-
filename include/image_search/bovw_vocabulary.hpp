#pragma once

#include <filesystem>
#include <opencv2/core.hpp>

namespace image_search {

class Dataset;
class LocalFeatureReader;

// Train the visual vocabulary using cached RootSIFT
// descriptors from HPatches training images only.
// Returns a V x 128 matrix of cluster centers.
cv::Mat train_bovw_vocabulary(
    const Dataset& dataset,
    const LocalFeatureReader& reader,
    int vocab_size = 256,
    unsigned int seed = 1,
    int max_iters = 30,
    double* feature_load_ms = nullptr
);

// Save the visual vocabulary to vocab.f32.
// Each row contains 128 float32 values, without a header.
void save_bovw_vocabulary(
    const std::filesystem::path& cache_dir,
    const cv::Mat& centers
);

} // namespace image_search
