#pragma once
#include "image_search/image_manifest.hpp"
#include "image_search/sift_extract.hpp"
#include <cstddef>
#include <filesystem>
#include <string>
#include <vector>
#include <unordered_map>

namespace image_search {
class LocalFeatureReader {
public:
    explicit LocalFeatureReader(const std::filesystem::path& cache_dir);

    // Metadata for every image, in cache order
    const std::vector<ImageManifestRow>& rows() const noexcept { 
        return rows_; 
    }

    // Retrieve fetaures by image ID or image index
    SiftFeatures load_features(const std::string& image_id) const;

    SiftFeatures load_features(std::size_t image_index) const;

private:
    std::filesystem::path local_path_;
    std::vector<ImageManifestRow> rows_;
    std::unordered_map<std::string, std::size_t> index_by_id_;

};

} // namespace image_search