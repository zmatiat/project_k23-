#include "image_search/lsh.hpp"
#include "image_search/distance.hpp"
#include "image_search/ranking.hpp"
#include <cmath>
#include <stdexcept>
#include <algorithm>
#include <cstdint>

namespace image_search {

LSH::LSH(int k, int L, double w, int dims, int num_vectors, unsigned int seed)
    : k_(k), L_(L), w_(w), dims_(dims), rng_(seed) { 
    table_size_=std::max (1, num_vectors/4);

    tables_.resize(L_, std::vector<std::vector<int>>(table_size_));

    // Initialize the parameters for the hash functions
    a_.resize(L_, std::vector<std::vector<double>>(k_, std::vector<double>(dims_)));
    b_.resize(L_, std::vector<double>(k_));
    
    //solve type mismatch issue by using value of type int64_t for r_ instead of int
    r_.resize(L_, std::vector<int64_t>(k_, 0)); 

    std::normal_distribution<double> dist_a(0.0, 1.0);       // a_i ~ N(0,1)
    std::uniform_real_distribution<double> dist_b(0.0, w_);  // b_i ~ U(0,w)
    std::uniform_int_distribution<int64_t> dist_r(1, 1000000); // r_i (random large integers)
    // Initialize the hash tables
    for (int i = 0; i < L_; ++i) {
        for (int j = 0; j < k_; ++j) {
            for (int d = 0; d < dims_; ++d) {
                a_[i][j][d] = dist_a(rng_);
            }
            b_[i][j] = dist_b(rng_);
            r_[i][j] = static_cast<int64_t>(dist_r(rng_));
        }
    }

    }

int LSH::compute_hash(const std::vector<double>& vec, int table_idx) const {
    // M = 2^32 - 5 (prime num)
    const int64_t M = 4294967291LL; 
    int64_t sum = 0;

    for (int i = 0; i < k_; ++i) {
        // 1. Dot product: a_i * vec
        double dot_product = 0.0;
        for (int d = 0; d < dims_; ++d) {
            dot_product += a_[table_idx][i][d] * vec[d];
        }
        
        // 2. h_i(p) = floor((a_i * p + b_i) / w)
        int64_t h_val = static_cast<int64_t>(std::floor((dot_product + b_[table_idx][i]) / w_));
        
        // 3. sum += r_i * h_i(p)
        sum += r_[table_idx][i] * h_val;
        
        // To avoid overflow, we can take mod M at each step
        sum %= M; 
    }
    
    // 4. g(p) = sum mod TableSize
    // The C++ mod can give a negative result, so we add M before the final mod
    int64_t final_hash = (sum % M + M) % M;
    return static_cast<int>(final_hash % table_size_);
}

void LSH::build(const std::vector<std::vector<double>>& database) {
    // change int to size_t for the loop variable to avoid signed/unsigned comparison
    for (size_t id = 0; id < database.size(); ++id) {
        const auto& vec = database[id];
        for (int i = 0; i < L_; ++i) {
            int hash_val = compute_hash(vec, i);
            tables_[i][hash_val].push_back(static_cast<int>(id));
        }
    }
}

std::vector<std::pair<int, double>> LSH::search(const std::vector<double>& query, 
                                                const std::vector<std::vector<double>>& database, 
                                                size_t top_k) const {
    std::set<int> candidate_ids; //for unique candidate IDs
    
    // collect candidate IDs from all L hash tables
    for (int i = 0; i < L_; ++i) {
        int hash_val = compute_hash(query, i);
        for (int id : tables_[i][hash_val]) {
            candidate_ids.insert(id);
        }
    }

    if (candidate_ids.empty()) {
        return {}; // return empty if no candidates found
    }

    // make a temp vector to hold the candidate descriptors and their original IDs
    std::vector<std::vector<double>> candidates_db;
    std::vector<int> original_ids;
    for (int id : candidate_ids) {
        candidates_db.push_back(database[id]);
        original_ids.push_back(id);
    }

    // calling ranking 
    auto ranked_results = image_search::rank_by_distance(query, candidates_db, top_k);

    // trnaslate the indices back to the original IDs and return the results
    std::vector<std::pair<int, double>> final_results;
    for (const auto& res : ranked_results) {
        final_results.push_back({original_ids[res.index], res.distance});
    }

    return final_results;
}

} // namespace image_search