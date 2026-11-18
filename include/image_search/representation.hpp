#pragma once
#include <opencv2/core.hpp>
#include <vector>

namespace image_search {
    //returns a normalized histogram 
    // shows how many sift descriptors of the image are closest to each cluster center, normalized by the total number of descriptors
    std::vector<double> compute_image_vector(const cv::Mat& image, const cv::Mat& centers);

    // Compute BoVW from existing SIFT descriptors.
    std::vector<double> compute_bovw_from_descriptors(const cv::Mat& descriptors, const cv::Mat& centers);
}