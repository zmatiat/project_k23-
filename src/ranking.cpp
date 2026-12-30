#include "image_search/ranking.hpp"
#include "image_search/distance.hpp"
#include <algorithm>

namespace image_search {
    std::vector<RankedResult> rank_by_distance(const std::vector<double>& query, const std::vector<std::vector<double>>& database, std::size_t top_k) {
        std::vector<RankedResult> results;
        for (std::size_t i = 0; i < database.size(); ++i) {
            double dist = euclidean_distance(query, database[i]);
            results.push_back({i, dist});
        }

        std::sort(results.begin(), results.end(), [](const RankedResult& a, const RankedResult& b) {
            // Break ties by the fixed database order, including at the Top-C cutoff.
            if (a.distance == b.distance) return a.index < b.index;
            return a.distance < b.distance;
        });
    if (results.size() > top_k) {
            results.resize(top_k);
        }
        return results;
    }
    
} // namespace image_search
