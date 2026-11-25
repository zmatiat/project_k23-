#include "image_search/hypercube.hpp"
#include "image_search/distance.hpp"
#include "image_search/ranking.hpp"
#include "image_search/index_io.hpp"
#include <cmath>
#include <algorithm>
#include <set>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>

namespace image_search {
namespace {
void require_hypercube(bool condition) {
    if (!condition) throw std::runtime_error("Invalid Hypercube index cache");
}
} // namespace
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

void Hypercube::save(index_io::Writer& writer) const {
    writer.u64(kproj_);
    writer.real(w_);
    writer.u64(dims_);
    writer.u64(table_size_);
    for (int projection = 0; projection < kproj_; ++projection) {
        for (double coefficient : a_[projection]) writer.real(coefficient);
        writer.real(b_[projection]);
        // unordered_map traversal order is not part of the saved format.
        std::vector<std::pair<int, int>> assignments(bit_assignments_[projection].begin(),
                                                      bit_assignments_[projection].end());
        std::sort(assignments.begin(), assignments.end());
        writer.u64(assignments.size());
        for (const auto& [cell, bit] : assignments) {
            writer.i64(cell);
            writer.u64(bit);
        }
    }
    for (const auto& bucket : table_) {
        writer.u64(bucket.size());
        for (int id : bucket) writer.u64(static_cast<std::uint64_t>(id));
    }
    std::ostringstream state;
    state.imbue(std::locale::classic());
    state << rng_;
    writer.text(state.str());
}

std::unique_ptr<Hypercube> Hypercube::load(index_io::Reader& reader,
    int kproj, double w, int dims, std::size_t database_size) {
    require_hypercube(kproj > 0 && kproj < std::numeric_limits<int>::digits &&
        dims > 0 && std::isfinite(w) && w > 0 && database_size > 0 &&
        database_size <= static_cast<std::size_t>(std::numeric_limits<int>::max()));
    const int table_size = 1 << kproj;
    require_hypercube(reader.size(kproj) == static_cast<std::size_t>(kproj));
    require_hypercube(reader.real() == w);
    require_hypercube(reader.size(dims) == static_cast<std::size_t>(dims));
    require_hypercube(reader.size(table_size) == static_cast<std::size_t>(table_size));
    // Bound both the projection arrays and the 2^k bucket array by file size.
    require_hypercube(static_cast<std::uint64_t>(kproj) <=
        reader.remaining() / 8 / (static_cast<std::uint64_t>(dims) + 1));
    require_hypercube(static_cast<std::uint64_t>(table_size) <= reader.remaining() / 8);
    auto result = std::unique_ptr<Hypercube>(new Hypercube);
    result->kproj_ = kproj;
    result->w_ = w;
    result->dims_ = dims;
    result->table_size_ = table_size;
    result->a_.resize(kproj, std::vector<double>(dims));
    result->b_.resize(kproj);
    result->bit_assignments_.resize(kproj);
    for (int projection = 0; projection < kproj; ++projection) {
        for (auto& coefficient : result->a_[projection]) coefficient = reader.real();
        const double offset = reader.real();
        require_hypercube(offset >= 0 && offset <= w);
        result->b_[projection] = offset;
        const auto count = reader.size(reader.remaining() / 16);
        require_hypercube(count > 0 && count <= reader.remaining() / 16);
        auto& assignments = result->bit_assignments_[projection];
        assignments.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            const auto cell = reader.i64();
            require_hypercube(cell >= std::numeric_limits<int>::min() &&
                              cell <= std::numeric_limits<int>::max());
            const int bit = static_cast<int>(reader.size(1));
            require_hypercube(assignments.emplace(static_cast<int>(cell), bit).second);
        }
    }
    result->table_.resize(table_size);
    std::vector<bool> seen(database_size, false);
    std::size_t assigned = 0;
    for (auto& bucket : result->table_) {
        const auto count = reader.size(database_size - assigned);
        require_hypercube(count <= reader.remaining() / 8);
        bucket.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            const auto id = reader.size(database_size - 1);
            require_hypercube(!seen[id]);
            seen[id] = true;
            bucket.push_back(static_cast<int>(id));
        }
        assigned += count;
    }
    require_hypercube(assigned == database_size);
    std::istringstream state(reader.text());
    state.imbue(std::locale::classic());
    require_hypercube(bool(state >> result->rng_));
    state >> std::ws;
    require_hypercube(state.eof());
    return result;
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
