#pragma once
#include <cstddef>
#include <vector>

namespace image_search {

    struct RankedResult {
        std::size_t index;
        double distance;
    };

    std::vector<RankedResult> rank_by_distance(const std::vector<double>& query, const std::vector<std::vector<double>>& database, std::size_t top_k = 10);

}
