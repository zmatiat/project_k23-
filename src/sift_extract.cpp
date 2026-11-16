#include <stdexcept>
#include "image_search/sift_extract.hpp"
#include <filesystem>
#include <opencv2/opencv.hpp>

namespace image_search {


cv::Mat load_image(const std :: filesystem ::path & path){
    
    //check if image exists
    if (!std::filesystem::exists(path)) {
        throw std::runtime_error("Image file does not exist: " + path.string());
    }
    //check if image is a regular file
    if (!std::filesystem::is_regular_file(path)) {
        throw std::runtime_error("Not a regular file: " + path.string());
    }

    cv::Mat image = cv::imread(path.string(), cv::IMREAD_GRAYSCALE); //read image in grayscale
    //check if image is empty
    if (image.empty()) {
        throw std::runtime_error("Image file is empty: " + path.string());
    }

    return image;
}

SiftFeatures extract_sift_features(const cv::Mat& image) {
    if (image.empty()) {
        throw std::runtime_error("Input image is empty");
    }

    SiftFeatures features;
    auto sift = cv::SIFT::create();
    // Detect keypoints and compute the corresponding descriptor rows.
    // noArray() means that no mask restricts the image region being processed.
    sift->detectAndCompute(image, cv::noArray(), features.keypoints, features.descriptors);
    
    return features;
}

cv::Mat extract_sift(const cv::Mat& image) {
    // Preserve the descriptor-only interface used by the BoVW pipeline.
    return extract_sift_features(image).descriptors;
}

}
