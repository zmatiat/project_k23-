#include "image_search/exact_search.hpp"
#include "image_search/ranking.hpp"

namespace image_search {

std::vector<RankedResult> exact_search(const std::vector<double>& query, const std::vector<std::vector<double>>& database, std::size_t top_k) {
    return rank_by_distance(query, database, top_k);
}

}