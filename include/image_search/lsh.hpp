#pragma once

#include <vector>
#include <random>
#include <set>
#include <cstdint> // for int64_t


namespace image_search {

class LSH {
public:

    LSH(int k, int L, double w, int dims, int num_vectors, unsigned int seed);

    void build(const std::vector<std::vector<double>>& database);

    std::vector<std::pair<int, double>> search(const std::vector<double>& query,
                                               const std::vector<std::vector<double>>& database,
                                               size_t top_k) const;

private:
    int k_;
    int L_;
    double w_;
    int dims_;
    int table_size_;

    std::vector<std::vector<std::vector<int>>> tables_;
    std::vector<std::vector<std::vector<double>>> a_;
    std::vector<std::vector<double>> b_;
    std::vector<std::vector<int64_t>> r_;

    std::mt19937 rng_;

    int compute_hash(const std::vector<double>& vec, int table_idx) const;
};

} // namespace image_search