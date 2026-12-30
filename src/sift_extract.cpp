#include <algorithm>
#include <numeric>
#include <stdexcept>
#include "image_search/sift_extract.hpp"
#include <filesystem>
#include <opencv2/opencv.hpp>
#include <cmath>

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

SiftFeatures extract_rootsift_features(const cv::Mat& image, int max_keypoints) {
    if (image.empty()) {
        throw std::runtime_error("Input image is empty");
    }

    if (max_keypoints <= 0) {
        throw std::invalid_argument("max_keypoints must be positive");
    }

    SiftFeatures features;

    // OpenCV may return extra keypoints tied at the response threshold.
    auto sift = cv::SIFT::create(max_keypoints);

    sift ->detectAndCompute(image, cv::noArray(), features.keypoints, features.descriptors);

    if (features.descriptors.empty()) {
        return features; 
    }

    // SIFT descriptors must be float32 vectors of length 128. 
    if (features.descriptors.type() != CV_32F || features.descriptors.cols != 128 || features.descriptors.rows != static_cast<int>(features.keypoints.size())) {
        throw std::runtime_error("Invalid SIFT features");
    }

    cv::Mat rootsift_descriptors(0, 128, CV_32F);
    std::vector<cv::KeyPoint> valid_keypoints;
    valid_keypoints.reserve(features.keypoints.size());

    // Select by response only on overflow. Keep OpenCV's order for ties.
    std::vector<int> indices(features.descriptors.rows);
    std::iota(indices.begin(), indices.end(), 0);
    if (features.descriptors.rows > max_keypoints) {
        std::stable_sort(indices.begin(), indices.end(), [&](int a, int b) {
            return features.keypoints[a].response > features.keypoints[b].response;
        });
    }

    for (int i : indices) {
        const float* d = features.descriptors.ptr<float>(i);

        double sum = 0.0;

        for (int j = 0; j < 128; ++j) {
            if (!std::isfinite(d[j]) || d[j] < 0.0f) {
                throw std::runtime_error("Invalid SIFT descriptor value");
            }
            sum += d[j];
        }

        // Discard zero descriptors and their corresponding keypoints.
        if (sum <= 0.0) {
            continue;
        }

        cv::Mat root(1, 128, CV_32F);
        float* r = root.ptr<float>(0);

        for (int j = 0; j < 128; ++j) {
            r[j] = static_cast<float>(std::sqrt(d[j] / sum));
        }

        rootsift_descriptors.push_back(root);
        valid_keypoints.push_back(features.keypoints[i]);
        if (rootsift_descriptors.rows == max_keypoints) {
            break;
        }
    }

    // Keep descriptors and keypoints aligned.
    features.descriptors = rootsift_descriptors;
    features.keypoints = valid_keypoints;

    return features;
}

cv::Mat extract_sift(const cv::Mat& image) {
    // Preserve the descriptor-only interface used by the BoVW pipeline.
    return extract_sift_features(image).descriptors;
}

}
