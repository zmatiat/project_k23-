#include "image_search/sift_feature_store.hpp"

#include <opencv2/core/version.hpp>
#include <array>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace image_search {
namespace {

// Stable non-cryptographic fingerprint, independent of absolute paths and
// timestamps so a delivered cache remains reusable after moving datasets.
// Include extraction settings and OpenCV version to avoid incompatible reuse.
std::string source_fingerprint(const std::filesystem::path& image_path) {
    std::ifstream input(image_path, std::ios::binary);
    if (!input) throw std::runtime_error("Cannot read source image: " + image_path.string());
    std::uint64_t hash = UINT64_C(14695981039346656037);
    const auto update = [&hash](unsigned char byte) {
        hash ^= byte;
        hash *= UINT64_C(1099511628211);
    };
    for (unsigned char byte : std::string("SIFT-default-v1:") + CV_VERSION) update(byte);
    std::array<char, 65536> buffer;
    while (input.read(buffer.data(), buffer.size()) || input.gcount() != 0) {
        for (std::streamsize i = 0; i < input.gcount(); ++i) {
            update(static_cast<unsigned char>(buffer[i]));
        }
    }
    if (!input.eof()) throw std::runtime_error("Cannot fingerprint image: " + image_path.string());
    std::ostringstream output;
    output << std::hex << std::setfill('0') << std::setw(16) << hash;
    return output.str();
}

std::filesystem::path checked_id(const std::string& image_id) {
    const std::filesystem::path path(image_id);
    if (path.empty() || path.is_absolute() || path.has_root_name()) {
        throw std::runtime_error("Cache image ID must be a relative path");
    }
    for (const auto& part : path) {
        if (part.empty() || part == "." || part == "..") {
            throw std::runtime_error("Invalid cache image ID: " + image_id);
        }
    }
    return path;
}

} // namespace

SiftFeatureStore::SiftFeatureStore(std::filesystem::path cache_directory)
    : cache_directory_(std::move(cache_directory)) {
    if (!cache_directory_.empty()) std::filesystem::create_directories(cache_directory_);
}

CachedSiftFeatures SiftFeatureStore::get(const std::filesystem::path& image_path,
                                       const std::string& image_id) {
    const auto id = checked_id(image_id);
    std::filesystem::path cache_path;
    if (!cache_directory_.empty()) {
        cache_path = cache_directory_ / id;
        cache_path += "-" + source_fingerprint(image_path) + ".yml.gz";
        if (std::filesystem::exists(cache_path)) {
            auto entry = load_sift_features(cache_path);
            if (entry.image_id != image_id) {
                throw std::runtime_error("SIFT cache image ID mismatch: " + cache_path.string());
            }
            ++cache_hits_;
            return entry;
        }
    }

    const auto image = load_image(image_path);
    CachedSiftFeatures entry{image_id, image.size(), extract_sift_features(image)};
    ++extractions_;
    if (!cache_path.empty()) {
        std::filesystem::create_directories(cache_path.parent_path());
        save_sift_features(cache_path, entry);
    }
    return entry;
}

} // namespace image_search
