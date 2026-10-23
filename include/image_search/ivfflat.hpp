#pragma once
#include <opencv2/core.hpp>
#include <vector>
#include <cstddef>

namespace image_search {
    cv::Mat build_ivfflat_centers(const std::vector<std::vector<double>>& database, int kclusters, unsigned seed);

    std::vector<std::vector<std::size_t>> build_inverted_lists(const std::vector<std::vector<double>>& database, const cv::Mat& centers);

    std::vector<std::size_t> find_nearest_clusters(const std::vector<double>& query, const cv::Mat& centers, int nprobe);

    std::vector<std::size_t> collect_candidates(const std::vector<std::size_t>& nearest_clusters, const std::vector<std::vector<std::size_t>>& inverted_lists);
}
