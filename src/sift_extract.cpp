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
    //read image in grayscale
    cv::Mat image = cv::imread(path.string(), cv::IMREAD_GRAYSCALE); //read image in grayscale
    //check if image is empty
    if (image.empty()) {
        throw std::runtime_error("Image file is empty: " + path.string());
    }

    return image;
}

cv::Mat extract_sift (const cv::Mat& image){
    
    if (image.empty()) {
        throw std::runtime_error("Input image is empty");
    }
    
    std::vector<cv::KeyPoint> keypoints;
    cv::Mat descriptors; //the 128-dimensional descriptor for each keypoint
    auto sift = cv::SIFT::create(); 
    sift->detectAndCompute(image, cv::noArray(), keypoints, descriptors);//execute the SIFT algorithm to detect keypoints and compute descriptor
    //return only descriptors 
    //reminder that image might not have any descriptors (the file that calls this function should handle that case)
    return descriptors;
}


}