#include "image_search/sift_feature_cache.hpp"

#include <opencv2/core/persistence.hpp>
#include <cmath>
#include <stdexcept>

namespace image_search {
namespace {

constexpr int format_version = 1;

void validate_entry(const CachedSiftFeatures& entry) {
    if (entry.image_id.empty() || entry.image_size.width <= 0 || entry.image_size.height <= 0) {
        throw std::runtime_error("Missing image ID or invalid image dimensions");
    }
    const auto& features = entry.features;
    const auto& descriptors = features.descriptors;
    if (descriptors.dims > 2 || descriptors.rows < 0 || features.keypoints.size() != static_cast<std::size_t>(descriptors.rows)) {
        throw std::runtime_error("Keypoints and descriptor rows must correspond");
    }
    // Images without any SIFT features are valid cache entries too.
    if (!descriptors.empty() && (descriptors.type() != CV_32F || descriptors.cols != 128 || !cv::checkRange(descriptors))) {
        throw std::runtime_error("Expected finite CV_32F descriptors with 128 columns");
    }
    if (descriptors.empty() && !features.keypoints.empty()) {
        throw std::runtime_error("Nonempty keypoints require descriptors");
    }
    for (const auto& keypoint : features.keypoints) {
        if (!std::isfinite(keypoint.pt.x) || !std::isfinite(keypoint.pt.y) || !std::isfinite(keypoint.size) || keypoint.size <= 0.0f || !std::isfinite(keypoint.angle) || !std::isfinite(keypoint.response)) {
            throw std::runtime_error("Invalid keypoint data");
        }
    }
}

} // namespace

void save_sift_features(const std::filesystem::path& path, const CachedSiftFeatures& entry) {
    validate_entry(entry);
    const auto parent = path.parent_path();
    if (!parent.empty() && !std::filesystem::is_directory(parent)) {
        throw std::runtime_error("SIFT cache directory does not exist: " + parent.string());
    }
    try {
        // Base64 preserves the descriptor matrix's float values exactly.
        cv::FileStorage file(path.string(), cv::FileStorage::WRITE | cv::FileStorage::FORMAT_YAML | cv::FileStorage::BASE64);
        if (!file.isOpened()) {
            throw std::runtime_error("Cannot write SIFT cache: " + path.string());
        }
        file << "format_version" << format_version << "algorithm" << "SIFT" << "image_id" << entry.image_id << "width" << entry.image_size.width << "height" << entry.image_size.height << "keypoints" << entry.features.keypoints << "descriptors" << entry.features.descriptors;
        file.release();
    } catch (const cv::Exception& error) {
        throw std::runtime_error("Cannot write SIFT cache " + path.string() + ": " + error.what());
    }
}

CachedSiftFeatures load_sift_features(const std::filesystem::path& path) {
    if (!std::filesystem::is_regular_file(path)) {
        throw std::runtime_error("SIFT cache file not found: " + path.string());
    }
    try {
        cv::FileStorage file(path.string(), cv::FileStorage::READ);
        if (!file.isOpened()) {
            throw std::runtime_error("Cannot open SIFT cache: " + path.string());
        }
        // Check metadata before reading the potentially large matrices.
        if (!file["format_version"].isInt() || static_cast<int>(file["format_version"]) != format_version || !file["algorithm"].isString() || static_cast<std::string>(file["algorithm"]) != "SIFT") {
            throw std::runtime_error("Unsupported SIFT cache format: " + path.string());
        }
        if (!file["image_id"].isString() || !file["width"].isInt() || !file["height"].isInt() || !file["keypoints"].isSeq() || !file["descriptors"].isMap()) {
            throw std::runtime_error("Missing SIFT cache fields: " + path.string());
        }
        CachedSiftFeatures entry;
        file["image_id"] >> entry.image_id;
        file["width"] >> entry.image_size.width;
        file["height"] >> entry.image_size.height;
        file["keypoints"] >> entry.features.keypoints;
        file["descriptors"] >> entry.features.descriptors;
        validate_entry(entry);
        return entry;
    } catch (const cv::Exception& error) {
        throw std::runtime_error("Cannot read SIFT cache " + path.string() + ": " + error.what());
    }
}

} // namespace image_search
