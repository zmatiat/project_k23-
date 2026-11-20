#pragma once

#include "image_search/sift_feature_cache.hpp"

namespace image_search {

// Loads reusable features when a cache directory is supplied. Otherwise
// extracts directly. Counters include training, database and query images.
class SiftFeatureStore {
public:
    explicit SiftFeatureStore(std::filesystem::path cache_directory = {});
    CachedSiftFeatures get(const std::filesystem::path& image_path,
                           const std::string& image_id);

    std::size_t cache_hits() const { return cache_hits_; }
    std::size_t extractions() const { return extractions_; }

private:
    std::filesystem::path cache_directory_;
    std::size_t cache_hits_ = 0;
    std::size_t extractions_ = 0;
};

} // namespace image_search
