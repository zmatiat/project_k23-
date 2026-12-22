#include "image_search/local_feature_writer.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace image_search {

namespace {
    constexpr double PI = 3.14159265358979323846;
    constexpr int DESCRIPTOR_SIZE = 128;
    constexpr int RECORD_SIZE = 4 + DESCRIPTOR_SIZE;

    // Little-endian float32 storage.
    static_assert(sizeof(float) == 4);
    static_assert(std::numeric_limits<float>::is_iec559);
    static_assert(std::endian::native == std::endian::little);

    // Validate the features before writing anything.
    void validate_features(const SiftFeatures& features) {
        const auto count = features.keypoints.size();

        if (count == 0) {
            if (!features.descriptors.empty()) {
                throw std::invalid_argument("Descriptors without keypoints");
            }
            return;
        }

        if (features.descriptors.type() != CV_32FC1 || features.descriptors.cols != DESCRIPTOR_SIZE || features.descriptors.rows != static_cast<int>(count)) {
            throw std::invalid_argument("Invalid RootSIFT descriptor matrix");
        }

        for (std::size_t i = 0; i < count; ++i) {
            const auto& kp = features.keypoints[i];
            
            if (!std::isfinite(kp.pt.x) || !std::isfinite(kp.pt.y) || !std::isfinite(kp.size) || kp.size <= 0.0f || !std::isfinite(kp.angle) || kp.angle < 0.0f) {
                throw std::invalid_argument("Invalid keypoint metadata");
            }

            const float* d = features.descriptors.ptr<float>(static_cast<int>(i));
            for (int j = 0; j < DESCRIPTOR_SIZE; ++j) {
                if (!std::isfinite(d[j]) || d[j] < 0.0f) {
                    throw std::invalid_argument("Invalid RootSIFT descriptor value");
                }
            }
        }
    }

} // anonymous namespace

LocalFeatureWriter::LocalFeatureWriter(const std::filesystem::path& cache_dir): cache_dir_(cache_dir) {
    std::filesystem::create_directories(cache_dir_);

    local_out_.open(cache_dir_ / "local.f32", std::ios::binary | std::ios::trunc);

    if (!local_out_) {
        throw std::runtime_error("Cannot open local.f32");
    }

}

void LocalFeatureWriter::append_image(const std::string& image_id, const std::filesystem::path& image_path, const cv::Size& image_size, const SiftFeatures& features) {
    if (finished_) {
        throw std::logic_error("Writer has already finished");
    }

    validate_features(features);

    // Check ID, dimensions and offests using the manifest.
    // If metadata is invalid, reject it before writing.
    manifest_.add_image(image_id, image_path, image_size.width, image_size.height, features.keypoints.size());

    for (int i = 0; i < features.descriptors.rows; ++i) {
        const auto& kp = features.keypoints[i];

        std::array<float, RECORD_SIZE> record{};

        //RootSIFT keypoint metadata
        record[0] = kp.pt.x;
        record[1] = kp.pt.y;

        // OpenCV KeyPoint.size describes keypoint scale
        record[2] = kp.size;

        // OpenCV stores angle in degrees.
        // Our format requires radians.
        record[3] = static_cast<float>(kp.angle * PI / 180.0);

        // Copy the 128 RootSIFT descriptor values.
        const float* descriptor = features.descriptors.ptr<float>(i);

        std::copy_n(descriptor, DESCRIPTOR_SIZE, record.begin() + 4);

        // Write 132 float32 values, without a header.
        local_out_.write(reinterpret_cast<const char*>(record.data()), sizeof(float) * record.size());

        if (!local_out_) {
            throw std::runtime_error("Error while writing local.f32");
        }
    }
}

void LocalFeatureWriter::finish() {
    if (finished_) {
        throw std::logic_error("Writer has already finished");
    }

    local_out_.flush();

    if (!local_out_) {
        throw std::runtime_error("Failed to flush local.f32");
    }

    local_out_.close();

    if (local_out_.fail()) {
        throw std::runtime_error("Failed to close local.f32");
    }

    // Save metadata after the binary data is written.
    manifest_.save(cache_dir_);
    finished_ = true;
}

} // namespace image_search
    