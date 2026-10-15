#include "image_search/evaluation.hpp"
#include <algorithm>

namespace image_search {

double recall_at_k(const std::vector<std::size_t>& ranked_indices, const std::vector<std::size_t>& relevant_indices, std::size_t k) {
    std::size_t relevant_count = 0;
    std::size_t limit = std::min(k, ranked_indices.size());
    for (std::size_t i = 0; i < limit; ++i) {
        if (std::find(relevant_indices.begin(), relevant_indices.end(), ranked_indices[i]) != relevant_indices.end()) {
            ++relevant_count;
        }
    }
    if (relevant_indices.empty()) {
        return 0.0; // Avoid division by zero
    }
    return static_cast<double>(relevant_count) / relevant_indices.size();

}

double precision_at_k(const std::vector<std::size_t>& ranked_indices, const std::vector<std::size_t>& relevant_indices, std::size_t k) {
    if (relevant_indices.empty()) {
        return 0.0; // Avoid division by zero
    }

    std::size_t relevant_count = 0;
    std::size_t limit = std::min(k, ranked_indices.size());
    double precision_sum = 0.0;

    for (std::size_t i = 0; i < limit; ++i) {
        if (std::find(relevant_indices.begin(), relevant_indices.end(), ranked_indices[i]) != relevant_indices.end()) {
            ++relevant_count;
            std::size_t current_k = i + 1; 
            precision_sum += static_cast<double>(relevant_count) / current_k;
        }
    }

    return precision_sum / relevant_indices.size();

}

}