#pragma once
#include <cstddef>
#include <vector>

namespace image_search {

double recall_at_k(const std::vector<std::size_t>& ranked_indices, const std::vector<std::size_t>& relevant_indices, std::size_t k);

double precision_at_k(const std::vector<std::size_t>& ranked_indices, const std::vector<std::size_t>& relevant_indices, std::size_t k);
}