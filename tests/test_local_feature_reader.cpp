
#include "image_search/local_feature_reader.hpp"
#include "image_search/local_feature_writer.hpp"

#include <opencv2/opencv.hpp>

#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace image_search;

void check(
    bool condition,
    const std::string& message
) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

int main() {
    const auto dir =
        std::filesystem::temp_directory_path() /
        ("test_cache_reader_" + std::to_string(
            std::chrono::steady_clock::now()
                .time_since_epoch().count()
        ));

    try {
        // Image 1: two keypoints.
        SiftFeatures first;

        first.keypoints.emplace_back(
            10.0f, 20.0f, 4.0f, 90.0f
        );

        first.keypoints.emplace_back(
            30.0f, 40.0f, 5.0f, 180.0f
        );

        first.descriptors =
            cv::Mat::zeros(2, 128, CV_32F);

        first.descriptors.at<float>(0, 7) = 1.0f;
        first.descriptors.at<float>(1, 0) = 0.6f;
        first.descriptors.at<float>(1, 1) = 0.8f;

        // Image 2: no keypoints.
        SiftFeatures empty;

        // Image 3: one keypoint.
        SiftFeatures third;

        third.keypoints.emplace_back(
            50.0f, 60.0f, 6.0f, 0.0f
        );

        third.descriptors =
            cv::Mat::zeros(1, 128, CV_32F);

        third.descriptors.at<float>(0, 2) = 1.0f;

        // Write the cache using Task 3.
        {
            LocalFeatureWriter writer(dir);

            writer.append_image(
                "v_bird/1",
                "sample/1.ppm",
                cv::Size(640, 480),
                first
            );

            writer.append_image(
                "v_bird/2",
                "sample/2.ppm",
                cv::Size(640, 480),
                empty
            );

            writer.append_image(
                "v_bird/3",
                "sample/3.ppm",
                cv::Size(640, 480),
                third
            );

            writer.finish();
        }

        // Read the same cache using Task 4.
        LocalFeatureReader reader(dir);

        // TEST 1: Manifest and offsets.
        check(reader.rows().size() == 3,
              "Wrong image count");

        check(
            reader.rows()[0].start == 0 &&
            reader.rows()[0].m == 2,
            "Wrong offsets for first image"
        );

        check(
            reader.rows()[1].start == 2 &&
            reader.rows()[1].m == 0,
            "Wrong offsets for empty image"
        );

        check(
            reader.rows()[2].start == 2 &&
            reader.rows()[2].m == 1,
            "Wrong offsets for third image"
        );

        // TEST 2: Load features by image ID.
        const auto restored =
            reader.load_features("v_bird/1");

        check(restored.keypoints.size() == 2,
              "Wrong keypoint count");

        check(
            restored.descriptors.rows == 2 &&
            restored.descriptors.cols == 128 &&
            restored.descriptors.type() == CV_32F,
            "Wrong descriptor shape"
        );

        check(
            restored.keypoints[0].pt.x == 10.0f &&
            restored.keypoints[0].pt.y == 20.0f &&
            restored.keypoints[0].size == 4.0f,
            "Wrong keypoint metadata"
        );

        check(
            std::abs(
                restored.keypoints[0].angle - 90.0f
            ) < 1e-4f &&
            std::abs(
                restored.keypoints[1].angle - 180.0f
            ) < 1e-4f,
            "Wrong radians-to-degrees conversion"
        );

        check(
            restored.descriptors.at<float>(0, 7)
                == 1.0f &&
            restored.descriptors.at<float>(1, 0)
                == 0.6f &&
            restored.descriptors.at<float>(1, 1)
                == 0.8f,
            "Wrong descriptor values"
        );

        // TEST 3: Empty image.
        const auto no_features =
            reader.load_features("v_bird/2");

        check(
            no_features.keypoints.empty() &&
            no_features.descriptors.empty(),
            "Empty image must return empty features"
        );

        // TEST 4: Load by index.
        const auto last =
            reader.load_features(std::size_t{2});

        check(
            last.keypoints.size() == 1 &&
            last.keypoints[0].pt.x == 50.0f &&
            last.descriptors.at<float>(0, 2)
                == 1.0f,
            "Wrong features for last image"
        );

        // TEST 5: Reject unknown image IDs.
        bool unknown_rejected = false;

        try {
            (void)reader.load_features(
                "does_not_exist"
            );
        } catch (const std::out_of_range&) {
            unknown_rejected = true;
        }

        check(
            unknown_rejected,
            "Unknown ID was accepted"
        );

        // TEST 6: Detect a truncated binary file.
        const auto local_file =
            dir / "local.f32";

        std::filesystem::resize_file(
            local_file,
            std::filesystem::file_size(local_file) - 1
        );

        bool invalid_size_rejected = false;

        try {
            LocalFeatureReader invalid_reader(dir);
            (void)invalid_reader;
        } catch (const std::runtime_error&) {
            invalid_size_rejected = true;
        }

        check(
            invalid_size_rejected,
            "Truncated local.f32 was accepted"
        );

        std::filesystem::remove_all(dir);

        std::cout
            << "test_local_feature_reader: ALL PASSED\n";

        return 0;

    } catch (const std::exception& e) {
        std::filesystem::remove_all(dir);

        std::cerr << "FAIL: "
                  << e.what() << '\n';

        return 1;
    }
}
