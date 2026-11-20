#pragma once

#include "image_search/dataset.hpp"

#include <opencv2/core.hpp>
#include <functional>

namespace image_search {

//returns up to S randomly sampled descriptors from the input descriptors matrix. if the input descriptors matrix has fewer than S rows, it returns all of them.
//if empty descriptors are passed, it throws a runtime_error exception.
cv::Mat sample_descriptors(const cv::Mat& descriptors,
                           int S,
                           unsigned int seed);

// collects sampled SIFT descriptors from all images in the training sequences (of the dataset) and ignores images with no descriptors 
cv::Mat collect_descriptors(const Dataset& dataset,
                            int S,
                            unsigned int seed);

// Reuse the same sampling logic with an image-to-descriptor loader, such
// as a SIFT feature cache. Sampling still uses seed + image_index.
cv::Mat collect_descriptors(const Dataset& dataset, int S, unsigned int seed,
    const std::function<cv::Mat(const std::filesystem::path&)>& load_descriptors);

} // namespace image_search
