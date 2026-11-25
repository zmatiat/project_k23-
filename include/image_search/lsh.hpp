#pragma once

#include <vector>
#include <random>
#include <set>
#include <cstdint> // for int64_t
#include <cstddef>
#include <memory>


namespace image_search {
namespace index_io { class Writer; class Reader; }

class LSH {
public:

    LSH(int k, int L, double w, int dims, int num_vectors, unsigned int seed);

    void build(const std::vector<std::vector<double>>& database);

    // Restore the actual hash functions and buckets, without rebuilding them.
    void save(index_io::Writer& writer) const;
    static std::unique_ptr<LSH> load(index_io::Reader& reader,
        int k, int L, double w, int dims, std::size_t database_size);

    std::vector<std::pair<int, double>> search(const std::vector<double>& query,
                                               const std::vector<std::vector<double>>& database,
                                               size_t top_k) const;

private:
    LSH() = default; // Loading assigns all fields before the object is exposed.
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
