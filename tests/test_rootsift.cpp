
#include "image_search/sift_extract.hpp"

#include <opencv2/opencv.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace image_search;

// Stop the test with a useful message when a check fails.
void check(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void test_rootsift(int max_keypoints) {
    // Create a reproducible image with enough texture
    // to produce SIFT keypoints.
    cv::Mat image(320, 320, CV_8UC1);
    cv::RNG rng(12345);
    rng.fill(image, cv::RNG::UNIFORM, 0, 256);

    // Run our RootSIFT implementation.
    auto features = extract_rootsift_features(
        image, max_keypoints
    );

    check(!features.descriptors.empty(),
          "No RootSIFT descriptors detected");

    // TEST 1: Maximum number of keypoints.
    check(features.descriptors.rows <= max_keypoints,
          "Too many keypoints");

    // TEST 2: Correct descriptor dimensions and type.
    check(features.descriptors.cols == 128,
          "Descriptor dimension is not 128");

    check(features.descriptors.type() == CV_32FC1,
          "Descriptor type is not CV_32FC1");

    // TEST 3: Every descriptor has a corresponding keypoint.
    check(features.descriptors.rows ==
              static_cast<int>(features.keypoints.size()),
          "Keypoints and descriptors are not aligned");

    // TEST 4: RootSIFT values and L2 normalization.
    for (int i = 0; i < features.descriptors.rows; ++i) {
        const float* d = features.descriptors.ptr<float>(i);

        for (int j = 0; j < 128; ++j) {
            check(std::isfinite(d[j]) && d[j] >= 0.0f,
                  "Invalid RootSIFT value");
        }

        double norm = cv::norm(
            features.descriptors.row(i), cv::NORM_L2
        );

        check(std::abs(norm - 1.0) < 1e-5,
              "RootSIFT descriptor is not L2-normalized");
    }

    // TEST 5: Compare with the RootSIFT mathematical formula.
    // Use the same SIFT configuration as our implementation.
    auto sift = cv::SIFT::create(max_keypoints);

    std::vector<cv::KeyPoint> raw_keypoints;
    cv::Mat raw_descriptors;

    sift->detectAndCompute(
        image, cv::noArray(),
        raw_keypoints, raw_descriptors
    );

    // Compare against the strongest detections, breaking ties by original order.
    std::vector<int> expected_indices;
    for (int i = 0; i < raw_descriptors.rows; ++i) {
        if (cv::countNonZero(raw_descriptors.row(i)) > 0) {
            expected_indices.push_back(i);
        }
    }
    if (raw_descriptors.rows > max_keypoints) {
        std::stable_sort(expected_indices.begin(), expected_indices.end(), [&](int a, int b) {
            return raw_keypoints[a].response > raw_keypoints[b].response;
        });
        if (expected_indices.size() > static_cast<size_t>(max_keypoints)) {
            expected_indices.resize(max_keypoints);
        }
    }

    int expected_row = 0;
    for (int i : expected_indices) {
        const float* raw = raw_descriptors.ptr<float>(i);

        double sum = 0.0;
        for (int j = 0; j < 128; ++j) {
            sum += raw[j];
        }

        check(expected_row < features.descriptors.rows,
              "Missing RootSIFT descriptor");

        // The corresponding keypoint must be preserved.
        const auto& original_point = raw_keypoints[i].pt;
        const auto& result_point =
            features.keypoints[expected_row].pt;

        check(
            std::abs(original_point.x - result_point.x) < 1e-4 &&
            std::abs(original_point.y - result_point.y) < 1e-4,
            "Keypoint order changed"
        );

        // Compare each value with sqrt(raw[j] / sum).
        const float* root =
            features.descriptors.ptr<float>(expected_row);

        for (int j = 0; j < 128; ++j) {
            double expected = std::sqrt(raw[j] / sum);

            check(std::abs(root[j] - expected) < 1e-5,
                  "Incorrect RootSIFT conversion");
        }

        ++expected_row;
    }

    check(expected_row == features.descriptors.rows,
          "Unexpected number of RootSIFT descriptors");

    std::cout << "PASS: RootSIFT extraction and conversion\n";
}

void test_empty_image() {
    bool threw = false;

    try {
        extract_rootsift_features(cv::Mat(), 500);
    } catch (const std::runtime_error&) {
        threw = true;
    }

    check(threw, "Empty image was not rejected");

    std::cout << "PASS: Empty image handling\n";
}

void test_invalid_keypoint_limit() {
    for (int limit : {0, -5}) {
        bool threw = false;

        try {
            cv::Mat image(100, 100, CV_8UC1,
                          cv::Scalar(128));
            extract_rootsift_features(image, limit);
        } catch (const std::invalid_argument&) {
            threw = true;
        }

        check(threw, "Invalid keypoint limit was accepted");
    }

    std::cout << "PASS: Invalid keypoint limit handling\n";
}

void test_no_features() {
    // Constant images have no useful SIFT features.
    cv::Mat image(200, 200, CV_8UC1,
                  cv::Scalar(128));

    auto features = extract_rootsift_features(image, 500);

    check(features.keypoints.empty(),
          "Unexpected keypoints in constant image");

    check(features.descriptors.empty(),
          "Unexpected descriptors in constant image");

    std::cout << "PASS: Image without features\n";
}

int main() {
    try {
        test_rootsift(40);
        test_rootsift(1); // The strongest detection can have multiple orientations.
        test_empty_image();
        test_invalid_keypoint_limit();
        test_no_features();

        std::cout << "\ntest_rootsift: ALL PASSED\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "\ntest_rootsift: FAIL: "
                  << e.what() << '\n';
        return 1;
    }
}
