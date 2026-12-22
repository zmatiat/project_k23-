
#include "image_search/local_feature_writer.hpp"

#include <opencv2/opencv.hpp>

#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace image_search;

void check(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

std::vector<std::string> split_tabs(
    const std::string& line
) {
    std::istringstream stream(line);
    std::vector<std::string> fields;
    std::string field;

    while (std::getline(stream, field, '\t')) {
        fields.push_back(field);
    }

    return fields;
}

int main() {
    const auto unique_id =
        std::chrono::steady_clock::now()
            .time_since_epoch().count();

    const auto dir =
        std::filesystem::temp_directory_path() /
        ("test_local_features_" + std::to_string(unique_id));

    try {
        // First image: two keypoints.
        SiftFeatures first;

        first.keypoints.emplace_back(
            10.0f, 20.0f, 4.0f, 90.0f
        );
        first.keypoints.emplace_back(
            30.0f, 40.0f, 5.0f, 180.0f
        );

        first.descriptors = cv::Mat::zeros(
            2, 128, CV_32F
        );

        first.descriptors.at<float>(0, 7) = 1.0f;
        first.descriptors.at<float>(1, 0) = 0.6f;
        first.descriptors.at<float>(1, 1) = 0.8f;

        // Second image: no keypoints.
        SiftFeatures empty;

        // Third image: one keypoint.
        SiftFeatures third;

        third.keypoints.emplace_back(
            50.0f, 60.0f, 6.0f, 0.0f
        );

        third.descriptors = cv::Mat::zeros(
            1, 128, CV_32F
        );
        third.descriptors.at<float>(0, 2) = 1.0f;

        LocalFeatureWriter writer(dir);

        writer.append_image(
            "v_bird/1", "sample/1.ppm",
            cv::Size(640, 480), first
        );

        // Duplicate image IDs must be rejected.
        bool duplicate_rejected = false;
        try {
            writer.append_image(
                "v_bird/1", "sample/1.ppm",
                cv::Size(640, 480), first
            );
        } catch (const std::invalid_argument&) {
            duplicate_rejected = true;
        }

        check(duplicate_rejected,
              "Duplicate image ID was accepted");

        writer.append_image(
            "v_bird/2", "sample/2.ppm",
            cv::Size(640, 480), empty
        );

        writer.append_image(
            "v_bird/3", "sample/3.ppm",
            cv::Size(640, 480), third
        );

        writer.finish();

        // TEST 1: Correct binary file size.
        // Three keypoints, 132 floats per keypoint.
        const auto expected_bytes =
            3 * 132 * sizeof(float);

        check(
            std::filesystem::file_size(
                dir / "local.f32"
            ) == expected_bytes,
            "Incorrect local.f32 file size"
        );

        // TEST 2: Check images.tsv offsets.
        std::ifstream manifest(dir / "images.tsv");

        check(static_cast<bool>(manifest),
              "images.tsv missing");

        const std::array<std::string, 3> ids = {
            "v_bird/1", "v_bird/2", "v_bird/3"
        };

        const std::array<std::string, 3> starts = {
            "0", "2", "2"
        };

        const std::array<std::string, 3> counts = {
            "2", "0", "1"
        };

        for (int i = 0; i < 3; ++i) {
            std::string line;

            check(
                static_cast<bool>(
                    std::getline(manifest, line)
                ),
                "Missing manifest row"
            );

            auto fields = split_tabs(line);

            check(fields.size() == 6,
                  "Manifest row must have 6 fields");

            check(fields[0] == ids[i],
                  "Wrong image ID");

            check(fields[4] == starts[i],
                  "Wrong start offset");

            check(fields[5] == counts[i],
                  "Wrong keypoint count");
        }

        std::string extra_line;
        check(!std::getline(manifest, extra_line),
              "Unexpected manifest row");

        // TEST 3: Read records from local.f32.
        std::ifstream binary(
            dir / "local.f32", std::ios::binary
        );

        check(static_cast<bool>(binary),
              "Cannot open local.f32");

        std::array<float, 132> r1{}, r2{}, r3{};

        binary.read(
            reinterpret_cast<char*>(r1.data()),
            sizeof(r1)
        );
        binary.read(
            reinterpret_cast<char*>(r2.data()),
            sizeof(r2)
        );
        binary.read(
            reinterpret_cast<char*>(r3.data()),
            sizeof(r3)
        );

        check(static_cast<bool>(binary),
              "Could not read all local feature records");

        constexpr double PI = 3.14159265358979323846;

        // First keypoint metadata.
        check(r1[0] == 10.0f && r1[1] == 20.0f,
              "Wrong first keypoint position");

        check(r1[2] == 4.0f,
              "Wrong keypoint scale");

        check(std::abs(r1[3] - PI / 2.0) < 1e-5,
              "Wrong angle conversion");

        // Descriptor begins at position 4.
        check(r1[4 + 7] == 1.0f,
              "Wrong first descriptor");

        // Second keypoint, 180 degrees -> pi radians.
        check(std::abs(r2[3] - PI) < 1e-5,
              "Wrong second angle");

        check(std::abs(r2[4] - 0.6f) < 1e-6 &&
              std::abs(r2[5] - 0.8f) < 1e-6,
              "Wrong second descriptor");

        // Third record belongs to v_bird/3.
        check(r3[0] == 50.0f &&
              r3[1] == 60.0f &&
              r3[4 + 2] == 1.0f,
              "Wrong third image features");

        std::filesystem::remove_all(dir);

        std::cout
            << "test_local_feature_writer: ALL PASSED\n";

        return 0;

    } catch (const std::exception& e) {
        std::filesystem::remove_all(dir);

        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
