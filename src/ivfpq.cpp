#include "image_search/ivfflat.hpp"
#include "image_search/ivfpq.hpp"
#include "image_search/kmeans.hpp"
#include "image_search/distance.hpp"
#include <stdexcept>
#include <limits>
#include <algorithm>
#include <cmath>

namespace image_search {
std::vector<std::vector<double>> build_ivfpq_residuals(const std::vector<std::vector<double>>& database, const cv::Mat& ivf_centers, const std::vector<std::vector<std::size_t>>& inverted_lists) {
    if (database.empty() || ivf_centers.empty() || database[0].size() != static_cast<std::size_t>(ivf_centers.cols) || inverted_lists.size() != static_cast<std::size_t>(ivf_centers.rows)) {
        throw std::invalid_argument("Invalid IVFPQ residual inputs");
    }
    std::vector<std::vector<double>> residuals(database.size());
    std::vector<bool> assigned(database.size(), false);

    for (std::size_t cluster = 0; cluster < inverted_lists.size(); ++cluster) {
        for (std::size_t index : inverted_lists[cluster]) {
            if (index >= database.size() || assigned[index] || database[index].size() != database[0].size()) {
                throw std::invalid_argument("Invalid or duplicate IVF assignment");
            }
            residuals[index].resize(database[0].size());
            for (std::size_t d = 0; d < database[index].size(); ++d) {
                residuals[index][d] = database[index][d] - static_cast<double>(ivf_centers.at<float>(static_cast<int>(cluster), static_cast<int>(d)));
            }
            assigned[index] = true;
        }
    }

    // Make sure all database vectors have been assigned to a cluster
    if (std::find(assigned.begin(), assigned.end(), false) != assigned.end()) {
        throw std::invalid_argument("IVFPQ inverted lists omit database vectors");
    }

    return residuals;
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
    if (codebook_size <= 0) {
        throw std::invalid_argument("PQ codebook size must be positive");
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

std::vector<std::size_t> encode_pq_vector(const std::vector<double>& vector, const std::vector<cv::Mat>& codebooks) {
    if (vector.empty()) {
        throw std::invalid_argument("PQ vector is empty");
    }
    if (codebooks.empty()) {
        throw std::invalid_argument("PQ codebooks are empty");
    }
    const int M = static_cast<int>(codebooks.size());
    auto subvectors = split_vectors(vector, M);

    std::vector<std::size_t> code;
    code.reserve(codebooks.size());

    for (std::size_t m = 0; m < codebooks.size(); ++m) {
        const cv::Mat& codebook = codebooks[m];
        if (codebook.empty()) {
            throw std::invalid_argument("PQ codebook is empty");
        }
        if (codebook.cols != static_cast<int>(subvectors[m].size())) {
            throw std::invalid_argument("PQ subvector and codebook dimensions do not match");
        }

        double best_distance = std::numeric_limits<double>::max();
        std::size_t best_centroid = 0;

        for (int c = 0; c < codebook.rows; ++c) {
            std::vector<double> centroid(subvectors[m].size());
            for (std::size_t j = 0; j < subvectors[m].size(); ++j) {
                centroid[j] = static_cast<double>(codebook.at<float>(c, static_cast<int>(j)));
            }
            double distance = euclidean_distance(subvectors[m], centroid);
            if (distance < best_distance) {
                best_distance = distance;
                best_centroid = static_cast<std::size_t>(c);
            }
        }
        code.push_back(best_centroid);
    }

    return code;
}

std::vector<std::vector<std::size_t>> encode_pq_database(const std::vector<std::vector<double>>& database, const std::vector<cv::Mat>& codebooks) {
    if (database.empty()) {
        throw std::invalid_argument("PQ database is empty");
    }
    if (codebooks.empty()) {
        throw std::invalid_argument("PQ codebooks are empty");
    }

    std::vector<std::vector<std::size_t>> codes;
    codes.reserve(database.size());

    for (const auto& vector : database) {
        codes.push_back(encode_pq_vector(vector, codebooks));
    }

    return codes;
}

double pq_distance(const std::vector<double>& query, const std::vector<std::size_t>& code, const std::vector<cv::Mat>& codebooks) {
    if (codebooks.empty()) {
        throw std::invalid_argument("PQ codebooks are empty");
    }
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
std::vector<RankedResult> rank_ivfpq_candidates(const std::vector<double>& query, const std::vector<std::vector<std::size_t>>& database_codes, const std::vector<std::size_t>& candidates, const std::vector<cv::Mat>& codebooks, std::size_t top_k) {
    if (codebooks.empty()) {
        throw std::invalid_argument("PQ codebooks are empty");
    }

    // Split the query into M subvectors 
    auto query_parts = split_vectors(query, static_cast<int>(codebooks.size()));
    
    // LUT[m][h] = distance from query part m
    // to centroid h of PQ codebook m
    std::vector<std::vector<double>> lut(codebooks.size());
    for (std::size_t m = 0; m < codebooks.size(); ++m) {
        const cv::Mat& codebook = codebooks[m];
        if (codebook.empty() || codebook.cols != static_cast<int>(query_parts[m].size())) {
            throw std::invalid_argument("INvalid PQ codebook dimension");
        }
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
    results.reserve(candidates.size());
    for (std::size_t index : candidates) {
        if (index >= database_codes.size() || database_codes[index].size() != codebooks.size()) {
            throw std::invalid_argument("Invalid candidate index or code ");
        }
        double distance = 0.0;
        for (std::size_t m = 0; m < codebooks.size(); ++m) {
            std::size_t code = database_codes[index][m];
            if (code >= lut[m].size()) {
                throw std::invalid_argument("Invalid PQ code index");
            }
            distance += lut[m][code];
        }
        results.push_back({index, distance});
    }
    // Sort by increasing distance
    std::sort(results.begin(), results.end(), [](const RankedResult& a, const RankedResult& b) {
        if (a.distance == b.distance) {
            return a.index < b.index; 
        }
        return a.distance < b.distance;
    });
    if (results.size() > top_k) {
        results.resize(top_k);
    }
    return results;
    
}

std::vector<RankedResult> ivfpq_search(const std::vector<double>& query, const std::vector<std::vector<std::size_t>>& database_codes, const cv::Mat& ivf_centers, const std::vector<std::vector<std::size_t>>& inverted_lists, const std::vector<cv::Mat>& codebooks, int nprobe, std::size_t top_k) {
    // Find the closest IVF clusters
    auto nearest_clusters = find_nearest_clusters(query, ivf_centers, nprobe);
    std::vector<RankedResult> results;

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
        results.insert(results.end(), cluster_results.begin(), cluster_results.end());
    }

    // Merge results from all clusters 
    std::sort(results.begin(), results.end(), [](const RankedResult& a, const RankedResult& b) {
        if (a.distance == b.distance) {
            return a.index < b.index; 
        }
        return a.distance < b.distance;
    });
    if (results.size() > top_k) {
        results.resize(top_k);
    }
    return results;
}

}