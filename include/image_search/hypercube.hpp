#pragma once
#include <vector>
#include <random>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <cstddef>
#include <memory>

namespace image_search {
namespace index_io { class Writer; class Reader; }

class Hypercube {
public:
    Hypercube(int kproj, double w, int dims, unsigned int seed);
    
    void build(const std::vector<std::vector<double>>& database);

    // Include projection-cell mappings and RNG state so new query cells receive
    // the same bits after loading as they would after a fresh construction.
    void save(index_io::Writer& writer) const;
    static std::unique_ptr<Hypercube> load(index_io::Reader& reader,
        int kproj, double w, int dims, std::size_t database_size);
    
    std::vector<std::pair<int, double>> search(
        const std::vector<double>& query, 
        const std::vector<std::vector<double>>& database, 
        int M, int probes, size_t top_k) const;

private:
    Hypercube() = default;
    int kproj_;
    double w_;
    int dims_;
    int table_size_;
    
    std::vector<std::vector<int>> table_; 
    
    std::vector<std::vector<double>> a_;
    std::vector<double> b_;
    mutable std::vector<std::unordered_map<int, int>> bit_assignments_;
    
    mutable std::mt19937 rng_;

    int compute_hash(const std::vector<double>& vec) const;
};

} // namespace image_search
