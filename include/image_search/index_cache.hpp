#pragma once

#include "image_search/hypercube.hpp"
#include "image_search/ivfpq.hpp"
#include "image_search/lsh.hpp"
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace image_search {

// Only construction settings belong here. C, nprobe, probes, Hypercube M and
// verification parameters are query settings and do not invalidate an index.
struct IndexCacheConfig {
    std::string method;
    unsigned seed = 0;
    int k = 4;
    int L = 5;
    double w = 0.05;
    int kproj = 10;
    int kclusters = 0;
    int pq_subspaces = 16;
    int nbits = 8;
};

// This contains only the search index. Raw BoVW vectors and SIFT features are
// not serialized here; in particular IVFPQ keeps its compressed storage.
struct CachedIndex {
    std::unique_ptr<LSH> lsh;
    std::unique_ptr<Hypercube> hypercube;
    cv::Mat ivf_centers;
    std::vector<std::vector<std::size_t>> inverted_lists;
    std::vector<cv::Mat> pq_codebooks;
    PqCodes pq_codes;
};

// Fingerprint the ordered database IDs/vectors, vocabulary and relevant build
// settings. File paths of the dataset/cache/output are not part of identity.
std::string index_cache_key(const IndexCacheConfig& config, const cv::Mat& vocabulary,
    const std::vector<std::string>& database_ids,
    const std::vector<std::vector<double>>& database);

// Missing file => cache miss. Incompatible or corrupt files throw runtime_error
// so a failed load never silently supplies a different index.
std::optional<CachedIndex> load_index_cache(const std::filesystem::path& file,
    const std::string& key, const IndexCacheConfig& config,
    std::size_t database_size, std::size_t dimensions);

void save_index_cache(const std::filesystem::path& file,
    const std::string& key, const IndexCacheConfig& config,
    std::size_t database_size, std::size_t dimensions, const CachedIndex& index);

} // namespace image_search
