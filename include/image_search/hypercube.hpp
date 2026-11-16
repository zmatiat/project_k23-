#pragma once
#include <vector>
#include <random>
#include <cstdint>
#include <unordered_map>
#include <utility>

namespace image_search {

class Hypercube {
public:
    Hypercube(int kproj, double w, int dims, unsigned int seed);
    
    void build(const std::vector<std::vector<double>>& database);
    
    std::vector<std::pair<int, double>> search(
        const std::vector<double>& query, 
        const std::vector<std::vector<double>>& database, 
        int M, int probes, size_t top_k) const;

private:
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