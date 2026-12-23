#include "image_search/local_feature_reader.hpp"
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace image_search {

namespace {

constexpr std::size_t RECORD_FLOATS = 132;
constexpr std::size_t RECORD_BYTES = RECORD_FLOATS * sizeof(float);

constexpr double PI = 3.14159265358979323846;

// The cache uses little-endian float32.
static_assert(sizeof(float) == 4);
static_assert(std::numeric_limits<float>::is_iec559);
static_assert(std::endian::native == std::endian::little);

// Parse integers from the TSV safely.
template <typename T>
T parse_number(const std::string& text) {
    T value{};
    
    const auto* begin = text.data();
    const auto* end = begin + text.size();

    const auto result = std::from_chars(begin, end, value);

    if (text.empty() || result.ec != std::errc{} || result.ptr != end) {
        throw std::runtime_error("Invalid numeric field in images.tsv: " + text);
    }

    return value;

}

// Seperate one TSV line into columns. 
std::vector<std::string> split_tsv(const std::string& line) {
    std::vector<std::string> fields;
    std::size_t start = 0;

    while (true) {
        auto tab = line.find('\t', start);

        if (tab == std::string::npos) {
            fields.push_back(line.substr(start));
            break;
        }

        fields.push_back(line.substr(start, tab - start));

        start = tab + 1;
    }

    return fields;
}

// Check one binary keypoint record.
void validate_record(const std::array<float, RECORD_FLOATS>& record) {
    for (float value : record) {
        if (!std::isfinite(value)) {
            throw std::runtime_error("Non-finite value in local.f32");
        }
    }

    if (record[2] < 0.0f) {
        throw std::runtime_error("Invalid keypoint scale in local.f32");
    }

    for (std::size_t j = 4; j < RECORD_FLOATS; ++j) {
        if (record[j] < 0.0f) {
            throw std::runtime_error("Negative RootSIFT value in local.f32");
        }
    }
}

} // anonymous namespace

LocalFeatureReader::LocalFeatureReader(const std::filesystem::path& cache_dir)
    : local_path_(cache_dir / "local.f32") {

    std::ifstream manifest(cache_dir / "images.tsv");

    if (!manifest) {
        throw std::runtime_error("Failed to open images.tsv");
    }

    std::size_t expected_start = 0;
    std::string line;

    while (std::getline(manifest, line)) {
        const auto fields = split_tsv(line);

        if (fields.size() != 6) {
            throw std::runtime_error("Expected 6 columns in images.tsv");
        }

        if (fields[0].empty() || fields[1].empty()) {
            throw std::runtime_error("Empty ID or path in images.tsv");
        }

        ImageManifestRow row{
            fields[0],
            std::filesystem::path(fields[1]),
            parse_number<int>(fields[2]),
            parse_number<int>(fields[3]),
            parse_number<std::size_t>(fields[4]),
            parse_number<std::size_t>(fields[5])
        };

        if (row.width <= 0 || row.height <= 0) {
            throw std::runtime_error("Invalid image dimensions in images.tsv");
        }

        // Every image must start where the previous image's features ended.
        if (row.start != expected_start) {
            throw std::runtime_error("Non-contiguous feature offsets in images.tsv");
        }

        if (row.m > std::numeric_limits<std::size_t>::max() - expected_start) {
            throw std::runtime_error("Feature offset overflow");
        }

        // Duplicate image IDs are not allowed.
        if (!index_by_id_.emplace(row.image_id, rows_.size()).second) {
            throw std::runtime_error("Duplicate ID in images.tsv: " + row.image_id);
        }

        expected_start += row.m;
        rows_.push_back(std::move(row));
    }

    if (manifest.bad()) {
        throw std::runtime_error("Error while reading images.tsv");
    }

    // Verify that the binary file contains exactly the number of records described by the TSV.
    if (expected_start > std::numeric_limits<std::uintmax_t>::max() / RECORD_BYTES) {
        throw std::runtime_error("Feature file size overflow");
    }

    const auto expected_bytes = static_cast<std::uintmax_t>(expected_start) * RECORD_BYTES;
    const auto actual_bytes = std::filesystem::file_size(local_path_);

    if (actual_bytes != expected_bytes) {
        throw std::runtime_error("local.f32 size does not match images.tsv");
    }
}

SiftFeatures LocalFeatureReader::load_features(const std::string& image_id) const {
    const auto it = index_by_id_.find(image_id);

    if (it == index_by_id_.end()) {
        throw std::out_of_range("Unknown image ID: " + image_id);
    }

    return load_features(it->second);
}

SiftFeatures LocalFeatureReader::load_features(std::size_t image_index) const {
    if (image_index >= rows_.size()) {
        throw std::out_of_range("Image index out of range");
    }

    const auto& row = rows_[image_index];

    SiftFeatures features;
    
    if (row.m == 0) {
        return features;
    }

    if (row.m > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error("Too many descriptors for cv::Mat");
    }

    if (row.start > static_cast<std::size_t>(std::numeric_limits<std::streamoff>::max() / RECORD_BYTES)) {
        throw std::runtime_error("Feature offset exceeds stream limit");
    }

    std::ifstream binary(local_path_, std::ios::binary);

    if (!binary) {
        throw std::runtime_error("Cannot open local.f32");
    }

    // start counts keypoints, not bytes.
    binary.seekg(static_cast<std::streamoff>(row.start * RECORD_BYTES));

    if (!binary) {
        throw std::runtime_error("Cannot seek in local.f32");
    }

    features.keypoints.reserve(row.m);
    features.descriptors = cv::Mat(static_cast<int>(row.m), 128, CV_32F);

    for(std::size_t i = 0; i < row.m; ++i) {
        std::array<float, RECORD_FLOATS> record;

        binary.read(reinterpret_cast<char*>(record.data()), sizeof(record));

        if (!binary) {
            throw std::runtime_error("Incomplete feature record in local.f32");
        }
    

        validate_record(record);

        // The writer stored the angle in radians.
        // OpenCV KeyPoint requires degrees.
        const float angle_degrees = static_cast<float>(record[3] * 180.0 / PI);

        features.keypoints.emplace_back(record[0], record[1], record[2], angle_degrees);

        float* descriptor = features.descriptors.ptr<float>(static_cast<int>(i));

        for (int j = 0; j < 128; ++j) {
            descriptor[j] = record[4 + j];
        }
    }
    return features;
}

} // namespace image_search