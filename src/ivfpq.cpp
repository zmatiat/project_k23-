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

std::vector<std::vector<std::vector<double>>> build_pq_subspaces(const std::vector<std::vector<double>>& database, int M) {
    if (database.empty()) {
        throw std::invalid_argument("PQ database is empty");
    }
    if (M <= 0) {
        throw std::invalid_argument("PQ M must be positive");
    }

    const std::size_t dims = database[0].size();

    if (dims == 0) {
        throw std::invalid_argument("PQ vectors have zero dimension");
    }

    if (dims % static_cast<std::size_t>(M) != 0) {
        throw std::invalid_argument("Vector dimension must be divisible by M");
    }

    std::vector<std::vector<std::vector<double>>> pq_subspaces(static_cast<std::size_t>(M));

    for (const auto& vector : database) {
        if (vector.size() != dims) {
            throw std::invalid_argument("All PQ vectors must have the same dimension");
        }
        auto parts = split_vectors(vector, M);
        for (int i = 0; i < M; ++i) {
            pq_subspaces[static_cast<std::size_t>(i)].push_back(parts[static_cast<std::size_t>(i)]);
        }
    }

    return pq_subspaces;

}
















}