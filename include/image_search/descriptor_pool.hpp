#pragma once

#include "image_search/dataset.hpp"

#include <opencv2/core.hpp>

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

} // namespace image_search