#pragma once
#include "image_search/ranking.hpp"
#include <cstddef>
#include <vector>

namespace image_search {
std::vector<RankedResult> exact_search(const std::vector<double>& query, const std::vector<std::vector<double>>& database, std::size_t top_k);

}