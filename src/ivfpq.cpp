#include "image_search/ivfflat.hpp"
#include "image_search/ivfpq.hpp"
#include "image_search/index_io.hpp"
#include "image_search/kmeans.hpp"
#include "image_search/distance.hpp"
#include <stdexcept>
#include <limits>
#include <algorithm>
#include <cmath>

namespace image_search {
namespace {

void validate_codebooks(const std::vector<cv::Mat>& codebooks, std::size_t dims) {
    if (codebooks.empty() || dims == 0 || dims % codebooks.size() != 0) {
        throw std::invalid_argument("Invalid PQ dimensions or empty codebooks");
    }
    for (const auto& codebook : codebooks) {
        if (codebook.empty() || codebook.type() != CV_32F || codebook.rows > 256 ||
            static_cast<std::size_t>(codebook.cols) != dims / codebooks.size()) {
            throw std::invalid_argument("PQ codebooks need 1..256 float centroids of matching dimension");
        }
    }
}

bool nearer(const RankedResult& a, const RankedResult& b) {
    return a.distance == b.distance ? a.index < b.index : a.distance < b.distance;
}

// Keep only top_k candidates while scanning. The heap root is the worst
// retained result, so query workspace does not grow with an IVF list's size.
void retain_candidate(std::vector<RankedResult>& heap, RankedResult candidate, std::size_t top_k) {
    if (top_k == 0) return;
    if (heap.size() < top_k) {
        heap.push_back(candidate);
        std::push_heap(heap.begin(), heap.end(), nearer);
    } else if (nearer(candidate, heap.front())) {
        std::pop_heap(heap.begin(), heap.end(), nearer);
        heap.back() = candidate;
        std::push_heap(heap.begin(), heap.end(), nearer);
    }
}

} // namespace

PqCodes::PqCodes(std::size_t count, std::size_t subquantizers, int nbits)
    : count_(count), subquantizers_(subquantizers), nbits_(nbits) {
    if (!subquantizers || nbits < 1 || nbits > 8) {
        throw std::invalid_argument("PQ codes require M > 0 and 1 <= nbits <= 8");
    }
    const auto limit = std::numeric_limits<std::size_t>::max();
    if (count > limit / subquantizers ||
        count * subquantizers > (limit - 7) / static_cast<std::size_t>(nbits)) {
        throw std::length_error("PQ code buffer size overflows");
    }
    bytes_.resize((count * subquantizers * static_cast<std::size_t>(nbits) + 7) / 8);
}

std::size_t PqCodes::bit_offset(std::size_t index, std::size_t subquantizer) const {
    if (index >= count_ || subquantizer >= subquantizers_) {
        throw std::out_of_range("PQ code index out of range");
    }
    return (index * subquantizers_ + subquantizer) * static_cast<std::size_t>(nbits_);
}

std::uint8_t PqCodes::get(std::size_t index, std::size_t subquantizer) const {
    const auto bit = bit_offset(index, subquantizer);
    const auto byte = bit / 8;
    const unsigned shift = static_cast<unsigned>(bit % 8);
    unsigned value = bytes_[byte] >> shift;
    if (shift + nbits_ > 8) value |= static_cast<unsigned>(bytes_[byte + 1]) << (8 - shift);
    return static_cast<std::uint8_t>(value & ((1u << nbits_) - 1u));
}

void PqCodes::set(std::size_t index, std::size_t subquantizer, std::size_t value) {
    const auto bit = bit_offset(index, subquantizer);
    if (value >= (1u << nbits_)) {
        throw std::invalid_argument("PQ centroid index does not fit nbits");
    }
    const auto byte = bit / 8;
    const unsigned shift = static_cast<unsigned>(bit % 8);
    const unsigned mask = ((1u << nbits_) - 1u) << shift;
    const unsigned encoded = static_cast<unsigned>(value) << shift;
    // Preserve adjacent indices when this value shares one or two bytes.
    bytes_[byte] = static_cast<std::uint8_t>((bytes_[byte] & ~mask) | (encoded & 0xffu));
    if (shift + nbits_ > 8) {
        bytes_[byte + 1] = static_cast<std::uint8_t>((bytes_[byte + 1] & ~(mask >> 8)) | (encoded >> 8));
    }
}

PqCode PqCodes::code(std::size_t index) const {
    if (index >= count_) throw std::out_of_range("PQ code index out of range");
    PqCode result(subquantizers_);
    for (std::size_t m = 0; m < subquantizers_; ++m) result[m] = get(index, m);
    return result;
}

void PqCodes::save(index_io::Writer& writer) const {
    if (!count_ || !subquantizers_ || nbits_ < 1 || nbits_ > 8) {
        throw std::runtime_error("Cannot save empty or invalid packed PQ codes");
    }
    writer.u64(count_);
    writer.u64(subquantizers_);
    writer.u64(static_cast<std::uint64_t>(nbits_));
    writer.u64(bytes_.size());
    writer.bytes(bytes_);
}

PqCodes PqCodes::load(index_io::Reader& reader, std::size_t count,
                      std::size_t subquantizers, int nbits) {
    if (!count || !subquantizers || nbits < 1 || nbits > 8) {
        throw std::runtime_error("Invalid expected packed PQ dimensions");
    }
    if (reader.u64() != count || reader.u64() != subquantizers ||
        reader.u64() != static_cast<std::uint64_t>(nbits)) {
        throw std::runtime_error("Packed PQ cache dimensions do not match");
    }
    const auto maximum = std::numeric_limits<std::size_t>::max();
    if (count > maximum / subquantizers ||
        count * subquantizers > (maximum - 7) / static_cast<std::size_t>(nbits)) {
        throw std::runtime_error("Packed PQ cache dimensions overflow");
    }
    const auto total_bits = count * subquantizers * static_cast<std::size_t>(nbits);
    const auto byte_count = (total_bits + 7) / 8;
    if (reader.u64() != byte_count || byte_count > reader.remaining()) {
        throw std::runtime_error("Invalid or truncated packed PQ cache buffer");
    }
    PqCodes result(count, subquantizers, nbits);
    reader.bytes(result.bytes_);
    // Padding belongs only to the final byte and is always zero on encoding.
    if (total_bits % 8 && (result.bytes_.back() >> (total_bits % 8)) != 0) {
        throw std::runtime_error("Nonzero padding bits in packed PQ cache");
    }
    return result;
}

std::vector<std::vector<double>> build_ivfpq_residuals(std::vector<std::vector<double>> database, const cv::Mat& ivf_centers, const std::vector<std::vector<std::size_t>>& inverted_lists) {
    if (database.empty() || database[0].empty() || ivf_centers.empty() || ivf_centers.type() != CV_32F || database[0].size() != static_cast<std::size_t>(ivf_centers.cols) || inverted_lists.size() != static_cast<std::size_t>(ivf_centers.rows)) {
        throw std::invalid_argument("Invalid IVFPQ residual inputs");
    }
    std::vector<bool> assigned(database.size(), false);

    for (std::size_t cluster = 0; cluster < inverted_lists.size(); ++cluster) {
        for (std::size_t index : inverted_lists[cluster]) {
            if (index >= database.size() || assigned[index] || database[index].size() != database[0].size()) {
                throw std::invalid_argument("Invalid or duplicate IVF assignment");
            }
            for (std::size_t d = 0; d < database[index].size(); ++d) {
                database[index][d] -= static_cast<double>(ivf_centers.at<float>(static_cast<int>(cluster), static_cast<int>(d)));
            }
            assigned[index] = true;
        }
    }

    // Make sure all database vectors have been assigned to a cluster
    if (std::find(assigned.begin(), assigned.end(), false) != assigned.end()) {
        throw std::invalid_argument("IVFPQ inverted lists omit database vectors");
    }

    return database;
}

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

std::vector<cv::Mat> train_pq_codebooks(const std::vector<std::vector<std::vector<double>>>& subspaces, int codebook_size, unsigned seed) {
    if (subspaces.empty()) {
        throw std::invalid_argument("PQ subspaces are empty");
    }
    if (codebook_size <= 0 || codebook_size > 256) {
        throw std::invalid_argument("PQ codebook size must be in [1, 256]");
    }

    std::vector<cv::Mat> codebooks;
    for (const auto& subspace : subspaces) {
        if (subspace.empty()) {
            throw std::invalid_argument("PQ subspace is empty");
        }
        if (codebook_size > static_cast<int>(subspace.size())) {
            throw std::invalid_argument("PQ codebook size cannot exceed number of training vectors");
        }
        const std::size_t dims = subspace[0].size();

        if (dims == 0) {
            throw std::invalid_argument("PQ subvectors have zero dimension");
        }

        cv::Mat training_data(static_cast<int>(subspace.size()), static_cast<int>(dims), CV_32F);
        for (std::size_t i = 0; i < subspace.size(); ++i) {
            if (subspace[i].size() != dims) {
                throw std::invalid_argument("PQ subvectors must have the same dimension");
            }
            for (std::size_t j = 0; j < dims; ++j) {
                training_data.at<float>(static_cast<int>(i), static_cast<int>(j)) = static_cast<float>(subspace[i][j]);
            }
        }
        cv::Mat centers = train_kmeans(training_data, codebook_size, seed, 50);
        codebooks.push_back(centers);
    }
    return codebooks;
}

std::vector<cv::Mat> train_pq_codebooks(const std::vector<std::vector<double>>& residuals,
                                      int M, int codebook_size, unsigned seed) {
    if (residuals.empty() || residuals[0].empty() || M <= 0 || residuals[0].size() % static_cast<std::size_t>(M) != 0 || codebook_size <= 0 || codebook_size > 256 || static_cast<std::size_t>(codebook_size) > residuals.size()) {
        throw std::invalid_argument("Invalid PQ training dimensions or codebook size");
    }
    const auto dims = residuals[0].size();
    for (const auto& residual : residuals) {
        if (residual.size() != dims) throw std::invalid_argument("Inconsistent PQ training dimensions");
    }
    const auto subdims = dims / static_cast<std::size_t>(M);
    std::vector<cv::Mat> codebooks;
    codebooks.reserve(static_cast<std::size_t>(M));
    // Only N*(d/M) floats are needed temporarily, rather than another N*d
    // doubles plus N*M small vectors for all subspaces at once.
    for (int m = 0; m < M; ++m) {
        cv::Mat training(static_cast<int>(residuals.size()), static_cast<int>(subdims), CV_32F);
        for (std::size_t i = 0; i < residuals.size(); ++i) {
            float* row = training.ptr<float>(static_cast<int>(i));
            for (std::size_t d = 0; d < subdims; ++d) {
                row[d] = static_cast<float>(residuals[i][static_cast<std::size_t>(m) * subdims + d]);
            }
        }
        codebooks.push_back(train_kmeans(training, codebook_size, seed, 50));
    }
    return codebooks;
}

PqCode encode_pq_vector(const std::vector<double>& vector, const std::vector<cv::Mat>& codebooks) {
    validate_codebooks(codebooks, vector.size());
    const auto subdims = vector.size() / codebooks.size();

    PqCode code;
    code.reserve(codebooks.size());

    for (std::size_t m = 0; m < codebooks.size(); ++m) {
        const cv::Mat& codebook = codebooks[m];
        double best_distance = std::numeric_limits<double>::max();
        std::size_t best_centroid = 0;

        for (int c = 0; c < codebook.rows; ++c) {
            double distance = 0.0;
            for (std::size_t j = 0; j < subdims; ++j) {
                const double diff = vector[m * subdims + j] - codebook.at<float>(c, static_cast<int>(j));
                distance += diff * diff;
            }
            if (distance < best_distance) {
                best_distance = distance;
                best_centroid = static_cast<std::size_t>(c);
            }
        }
        code.push_back(static_cast<std::uint8_t>(best_centroid));
    }

    return code;
}

PqCodes encode_pq_database(const std::vector<std::vector<double>>& database, const std::vector<cv::Mat>& codebooks, int nbits) {
    if (database.empty()) {
        throw std::invalid_argument("PQ database is empty");
    }
    validate_codebooks(codebooks, database[0].size());
    PqCodes codes(database.size(), codebooks.size(), nbits);
    for (const auto& codebook : codebooks) {
        if (codebook.rows > (1 << nbits)) {
            throw std::invalid_argument("PQ codebook size exceeds nbits capacity");
        }
    }

    for (std::size_t i = 0; i < database.size(); ++i) {
        if (database[i].size() != database[0].size()) {
            throw std::invalid_argument("Inconsistent PQ database dimensions");
        }
        const auto code = encode_pq_vector(database[i], codebooks);
        for (std::size_t m = 0; m < codebooks.size(); ++m) codes.set(i, m, code[m]);
    }

    return codes;
}

double pq_distance(const std::vector<double>& query, std::span<const std::uint8_t> code, const std::vector<cv::Mat>& codebooks) {
    validate_codebooks(codebooks, query.size());
    if (code.size() != codebooks.size()) {
        throw std::invalid_argument("PQ code size does not match codebooks");
    }
    auto query_parts = split_vectors(query, static_cast<int>(codebooks.size()));
    double total_distance = 0.0;
    for (std::size_t m = 0; m < codebooks.size(); ++m) {
        const cv::Mat& codebook = codebooks[m];
        if (code[m] >= static_cast<std::size_t>(codebook.rows)) {
            throw std::invalid_argument("Invalid PQ centroid index");
        }
        std::vector<double> centroid(query_parts[m].size());
        for (std::size_t j = 0; j < centroid.size(); ++j) {
            centroid[j] = static_cast<double>(codebook.at<float>(static_cast<int>(code[m]), static_cast<int>(j)));
        }
        double d = euclidean_distance(query_parts[m], centroid);
        total_distance += d * d; // accumulate squared distances
    }

    return total_distance;
}

// The query is the residual q - c for one IVF cluster.
// Build a lookup table once and use it for all candidates.
std::vector<RankedResult> rank_ivfpq_candidates(const std::vector<double>& query, const PqCodes& database_codes, const std::vector<std::size_t>& candidates, const std::vector<cv::Mat>& codebooks, std::size_t top_k) {
    validate_codebooks(codebooks, query.size());
    if (database_codes.subquantizers() != codebooks.size()) {
        throw std::invalid_argument("PQ code size does not match codebooks");
    }
    if (top_k == 0) return {};

    // Split the query into M subvectors 
    auto query_parts = split_vectors(query, static_cast<int>(codebooks.size()));
    
    // LUT[m][h] = distance from query part m
    // to centroid h of PQ codebook m
    std::vector<std::vector<double>> lut(codebooks.size());
    for (std::size_t m = 0; m < codebooks.size(); ++m) {
        const cv::Mat& codebook = codebooks[m];
        lut[m].resize(static_cast<std::size_t>(codebook.rows));

        for (int h = 0; h < codebook.rows; ++h) {
            double squared_distance = 0.0;
            for (int d = 0; d < codebook.cols; ++d) {
                double diff = query_parts[m][static_cast<std::size_t>(d)] - static_cast<double>(codebook.at<float>(h, d));
                squared_distance += diff * diff;
            }
            lut[m][static_cast<std::size_t>(h)] = squared_distance;
        }
    }

    // Rank candidates using the LUT
    std::vector<RankedResult> results;
    results.reserve(std::min(top_k, candidates.size()));
    for (std::size_t index : candidates) {
        if (index >= database_codes.size()) {
            throw std::invalid_argument("Invalid candidate index or code ");
        }
        double distance = 0.0;
        for (std::size_t m = 0; m < codebooks.size(); ++m) {
            std::size_t code = database_codes.get(index, m);
            if (code >= lut[m].size()) {
                throw std::invalid_argument("Invalid PQ code index");
            }
            distance += lut[m][code];
        }
        retain_candidate(results, {index, distance}, top_k);
    }
    // Sort by increasing distance
    std::sort(results.begin(), results.end(), nearer);
    return results;
    
}

std::vector<RankedResult> ivfpq_search(const std::vector<double>& query, const PqCodes& database_codes, const cv::Mat& ivf_centers, const std::vector<std::vector<std::size_t>>& inverted_lists, const std::vector<cv::Mat>& codebooks, int nprobe, std::size_t top_k) {
    if (ivf_centers.type() != CV_32F || inverted_lists.size() != static_cast<std::size_t>(ivf_centers.rows)) {
        throw std::invalid_argument("Invalid IVFPQ centers or inverted lists");
    }
    // Find the closest IVF clusters
    auto nearest_clusters = find_nearest_clusters(query, ivf_centers, nprobe);
    std::vector<RankedResult> results;
    results.reserve(std::min(top_k, database_codes.size()));

    // Process each selected IVF cluster separately
    for (std::size_t cluster : nearest_clusters) {
        if (cluster >= inverted_lists.size()) {
            throw std::invalid_argument("Invalid IVF cluster index");
        }
        if (ivf_centers.cols != static_cast<int>(query.size())) {
            throw std::invalid_argument("Query and IVF center dimensions do not match");
        }

        // Compute the query residual q-c
        std::vector<double> query_residual(query.size());
        for (std::size_t d = 0; d < query.size(); ++d) {
            query_residual[d] = query[d] - static_cast<double>(ivf_centers.at<float>(static_cast<int>(cluster), static_cast<int>(d)));
        }

        // Build LUT and rank candidates for this cluster
        auto cluster_results = rank_ivfpq_candidates(query_residual, database_codes, inverted_lists[cluster], codebooks, top_k);
        for (const auto& candidate : cluster_results) retain_candidate(results, candidate, top_k);
    }

    // Merge results from all clusters 
    std::sort(results.begin(), results.end(), nearer);
    return results;
}

}
