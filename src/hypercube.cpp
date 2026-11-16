#include "image_search/hypercube.hpp"
#include "image_search/distance.hpp"
#include "image_search/ranking.hpp"
#include <cmath>
#include <algorithm>
#include <set>

namespace image_search {
Hypercube::Hypercube(int kproj, double w , int dims, unsigned int seed)
    : kproj_(kproj), w_(w), dims_(dims), rng_(seed) {
    table_size_ = 1 << kproj_; // 2^kproj
    table_.resize(table_size_); 

    // Initialize the parameters for the hash functions
    a_.resize(kproj_, std::vector<double>(dims_));
    b_.resize(kproj_);
    bit_assignments_.resize(kproj_);

    std::normal_distribution<double> dist_a(0.0, 1.0);       // a_i ~ N(0,1)
    std::uniform_real_distribution<double> dist_b(0.0, w_);  // b_i ~ U(0,w)

    for (int i = 0; i < kproj_; ++i) {
        for (int d = 0; d < dims_; ++d) {
            a_[i][d] = dist_a(rng_);
        }
        b_[i] = dist_b(rng_);
    }

}


int Hypercube::compute_hash(const std::vector<double>& vec) const {
    int hash_value = 0;
    for (int i = 0; i < kproj_; ++i) {
        double dot_product = 0.0;
        for (int d = 0; d < dims_; ++d) {
            dot_product += a_[i][d] * vec[d];
        }
        int h_i = static_cast<int>(std::floor((dot_product + b_[i]) / w_));

        //Map each projection cell to a random bit. The mapping must be
        //persistent so that the same cell gets the same cube coordinate.
        auto& assignments = bit_assignments_[i];
        auto assignment = assignments.find(h_i);
        if (assignment == assignments.end()) {
            std::uniform_int_distribution<int> bit_distribution(0, 1);
            assignment = assignments.emplace(h_i, bit_distribution(rng_)).first;
        }
        hash_value |= assignment->second << i;
    }
    return hash_value;
}

void Hypercube::build(const std::vector<std::vector<double>>& database) {
    for (size_t idx = 0; idx < database.size(); ++idx) {
        int hash_value = compute_hash(database[idx]);
        table_[hash_value].push_back(static_cast<int>(idx));
    }
}

std::vector<std::pair<int, double>> Hypercube::search(
    const std::vector<double>& query, 
    const std::vector<std::vector<double>>& database, 
    int M, int probes, size_t top_k) const {

    //find the hash of the query vector
    int q_hash = compute_hash(query);

    //find the probes closest vertcises with hamming distance
    std::vector<std::pair<int, int>> dist_to_vertex; // <Hamming Distance, Vertex ID>
    
    for (int v = 0; v < table_size_; ++v) {
        // compute hamming distance (how many bits are diff)
        int hamming_dist = __builtin_popcount(q_hash ^ v); 
        dist_to_vertex.push_back({hamming_dist, v});
    }

    //sort to get the closest vertices first (smallest hamming distance)
    std::sort(dist_to_vertex.begin(), dist_to_vertex.end());

    // collect candidates 
    std::set<int> candidate_ids;
    
    int vertices_checked = 0;
    for (const auto& p : dist_to_vertex) {
        if (vertices_checked >= probes) break; //stop if we have reached limit probes 
        int vertex = p.second;
        
        for (int id : table_[vertex]) {
            candidate_ids.insert(id);
            if (candidate_ids.size() >= static_cast<size_t>(M)) break; // stopped if we have reached limit M 
        }
        vertices_checked++;
        if (candidate_ids.size() >= static_cast<size_t>(M)) break;
    }

    if (candidate_ids.empty()) {
        return {}; //nothing was found 
    }

    // Prepare the candidate database and their original IDs for ranking
    std::vector<std::vector<double>> candidates_db;
    std::vector<int> original_ids;
    
    for (int id : candidate_ids) {
        candidates_db.push_back(database[id]);
        original_ids.push_back(id);
    }

    //call rank which calls distance to rank the candidates based on their distance to the query vector
    auto ranked_results = image_search::rank_by_distance(query, candidates_db, top_k);

    // return the right Ids 
    std::vector<std::pair<int, double>> final_results;
    for (const auto& res : ranked_results) {
        final_results.push_back({original_ids[res.index], res.distance});
    }

    return final_results;
}

}