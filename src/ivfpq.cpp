#include "image_search/ivfflat.hpp"
#include "image_search/ivfpq.hpp"
#include <stdexcept>

namespace image_search {
std::vector<std::vector<double>> split_vectors(const std::vector<double>& vectors, int M) {
    if (vectors.empty()) {
        throw std::invalid_argument("PQ vector is empty");
    }
    if (M <= 0) {
        throw std::invalid_argument("PQ M must be positive");
    }
    if (vectors.size() % static_cast<size_t>(M) != 0) {
        throw std::invalid_argument("Vector dimension must be divisible by M");
    }
    const std::size_t subvector_size = vectors.size() / static_cast<std::size_t>(M);
    std::vector<std::vector<double>> subvectors;
    for (int i = 0; i < M; ++i) {
        std::size_t start_index = static_cast<std::size_t>(i) * subvector_size;
        std::size_t end_index = start_index + subvector_size;
        subvectors.emplace_back(vectors.begin() + static_cast<std::ptrdiff_t>(start_index), vectors.begin() + static_cast<std::ptrdiff_t>(end_index));
    }
    return subvectors;
}
}