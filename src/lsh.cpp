#include "image_search/lsh.hpp"
#include "image_search/distance.hpp"
#include "image_search/ranking.hpp"
#include "image_search/index_io.hpp"
#include <cmath>
#include <stdexcept>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <locale>
#include <sstream>

namespace image_search {

namespace {
void require_lsh(bool condition) {
    if (!condition) throw std::runtime_error("Invalid LSH index cache");
}

std::uint64_t bounded_product(std::uint64_t a, std::uint64_t b, std::uint64_t limit) {
    require_lsh(a == 0 || b <= limit / a);
    return a * b;
}
} // namespace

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

void LSH::save(index_io::Writer& writer) const {
    writer.u64(k_);
    writer.u64(L_);
    writer.real(w_);
    writer.u64(dims_);
    writer.u64(table_size_);
    for (int table = 0; table < L_; ++table) {
        for (int projection = 0; projection < k_; ++projection) {
            for (double coefficient : a_[table][projection]) writer.real(coefficient);
            writer.real(b_[table][projection]);
            writer.i64(r_[table][projection]);
        }
    }
    for (const auto& table : tables_) {
        for (const auto& bucket : table) {
            writer.u64(bucket.size());
            for (int id : bucket) writer.u64(static_cast<std::uint64_t>(id));
        }
    }
    std::ostringstream state;
    state.imbue(std::locale::classic());
    state << rng_;
    writer.text(state.str());
}

std::unique_ptr<LSH> LSH::load(index_io::Reader& reader,
    int k, int L, double w, int dims, std::size_t database_size) {
    require_lsh(k > 0 && L > 0 && dims > 0 && std::isfinite(w) && w > 0 &&
                database_size > 0 && database_size <= static_cast<std::size_t>(std::numeric_limits<int>::max()));
    const int table_size = std::max(1, static_cast<int>(database_size) / 4);
    require_lsh(reader.size(k) == static_cast<std::size_t>(k));
    require_lsh(reader.size(L) == static_cast<std::size_t>(L));
    require_lsh(reader.real() == w);
    require_lsh(reader.size(dims) == static_cast<std::size_t>(dims));
    require_lsh(reader.size(table_size) == static_cast<std::size_t>(table_size));

    // Every projection coefficient and bucket needs at least one 8-byte field.
    // Reject impossible layouts before allocating any nested vector arrays.
    const auto fields = reader.remaining() / 8;
    const auto projections = bounded_product(k, L, fields);
    bounded_product(projections, static_cast<std::uint64_t>(dims) + 2, fields);
    bounded_product(L, table_size, fields);
    auto result = std::unique_ptr<LSH>(new LSH);
    result->k_ = k;
    result->L_ = L;
    result->w_ = w;
    result->dims_ = dims;
    result->table_size_ = table_size;
    result->a_.resize(L, std::vector<std::vector<double>>(k, std::vector<double>(dims)));
    result->b_.resize(L, std::vector<double>(k));
    result->r_.resize(L, std::vector<std::int64_t>(k));
    for (int table = 0; table < L; ++table) {
        for (int projection = 0; projection < k; ++projection) {
            for (auto& coefficient : result->a_[table][projection]) coefficient = reader.real();
            const double offset = reader.real();
            require_lsh(offset >= 0 && offset <= w);
            result->b_[table][projection] = offset;
            const auto multiplier = reader.i64();
            require_lsh(multiplier >= 1 && multiplier <= 1000000);
            result->r_[table][projection] = multiplier;
        }
    }
    result->tables_.resize(L, std::vector<std::vector<int>>(table_size));
    for (auto& table : result->tables_) {
        std::vector<bool> seen(database_size, false);
        std::size_t assigned = 0;
        for (auto& bucket : table) {
            const auto count = reader.size(database_size - assigned);
            require_lsh(count <= reader.remaining() / 8);
            bucket.reserve(count);
            for (std::size_t i = 0; i < count; ++i) {
                const auto id = reader.size(database_size - 1);
                require_lsh(!seen[id]);
                seen[id] = true;
                bucket.push_back(static_cast<int>(id));
            }
            assigned += count;
        }
        require_lsh(assigned == database_size);
    }
    std::istringstream state(reader.text());
    state.imbue(std::locale::classic());
    require_lsh(bool(state >> result->rng_));
    state >> std::ws;
    require_lsh(state.eof());
    return result;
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
