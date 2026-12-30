#include "image_search/ivfflat.hpp"
#include "image_search/kmeans.hpp"
#include "image_search/distance.hpp"
#include <limits>
#include <stdexcept>
#include <algorithm>
#include <utility>
#include <cmath>
#include <iostream>
#include <numeric>
#include <random>

namespace image_search {

cv::Mat build_ivfflat_centers(const std::vector<std::vector<double>>& database, int kclusters, unsigned seed) {
    if (database.empty()) {
        throw std::invalid_argument("IVFFlat database is empty");
    }
    const std::size_t N = database.size();
    const std::size_t dims = database[0].size();

    if (dims == 0) {
        throw std::invalid_argument("IVFFlat vectors have zero dimension");
    }

    if (kclusters <= 0 || static_cast<std::size_t>(kclusters) > N) {
        throw std::invalid_argument("Invalid number of IVF clusters");
    }

    // Check that all vectors have the same dimension
    for (const auto& vec : database) {
        if (vec.size() != dims) {
            throw std::invalid_argument("All IVFFlat vectors must have the same dimension");
        }
    }

    // Select approximately sqrt(N) vectors for IVF k-means training
    std::size_t sample_size = static_cast<std::size_t>(std::ceil(std::sqrt(static_cast<double>(N))));
    
    // K-means needs at least kclusters training vectors
    sample_size = std::max(sample_size, static_cast<std::size_t>(kclusters));
    sample_size = std::min(sample_size, N);

    // Create indices for all database vectors
    std::vector<std::size_t> indices(N);
    std::iota(indices.begin(), indices.end(), 0);

    // Shuffle indices using the provided seed
    std::mt19937 rng(seed);
    std::shuffle(indices.begin(), indices.end(), rng);

    // Create the training matrix using only the sampled vectors
    cv::Mat sample(static_cast<int>(sample_size), static_cast<int>(dims), CV_32F);
    for (std::size_t i = 0; i < sample_size; ++i) {
        const auto& vec = database[indices[i]];
        float* row_ptr = sample.ptr<float>(static_cast<int>(i));

        for (std::size_t j = 0; j < dims; ++j) {
            row_ptr[static_cast<int>(j)] = static_cast<float>(vec[j]);
        }
    }

    std::cout << "IVF k-means training vectors: " << sample_size << " / " << N << "\n";

    // Train IVF centers using the sampled vectors
    return image_search::train_kmeans(sample, kclusters, seed, 50);

}


std::vector<std::vector<std::size_t>> build_inverted_lists(const std::vector<std::vector<double>>& database, const cv::Mat& centers) {
    if (database.empty()) {
        throw std::invalid_argument("IVFFlat database is empty");
    }
    if (centers.empty()) {
        throw std::invalid_argument("IVFFlat centers are empty");
    }
    const std::size_t dims = database[0].size();

    if (centers.cols != static_cast<int>(dims)) {
        throw std::invalid_argument("Database vectors and IVFFlat centers have different dimensions");
    }
    std::vector<std::vector<std::size_t>> inverted_lists(static_cast<std::size_t>(centers.rows));
    for (std::size_t i = 0; i < database.size(); ++i) {
        if (database[i].size() != dims) {
            throw std::invalid_argument("All IVFFlat vectors must have the same dimension");
        }
        double best_distance = std::numeric_limits<double>::max();
        int best_cluster = -1;

        for (int c = 0; c < centers.rows; ++c) {
            std::vector<double> center(dims);
            for (std::size_t j = 0; j < dims; ++j) {
                center[j] = static_cast<double>(centers.at<float>(c, static_cast<int>(j)));
            }
            double distance = euclidean_distance(database[i], center);
            if (distance < best_distance) {
                best_distance = distance;
                best_cluster = c;
            }
        }
        inverted_lists[static_cast<std::size_t>(best_cluster)].push_back(i);
    }
    return inverted_lists;
    
}

std::vector<std::size_t> find_nearest_clusters(const std::vector<double>& query, const cv::Mat& centers, int nprobe) {
    if (centers.empty()) {
        throw std::invalid_argument("IVFFlat centers are empty");
    }
    if (query.empty()) {
        throw std::invalid_argument("IVFFlat query is empty");
    }

    if (centers.cols != static_cast<int>(query.size())) {
        throw std::invalid_argument("Query and IVFFlat centers have different dimensions");
    }

    if (nprobe <= 0 || nprobe > centers.rows) {
        throw std::invalid_argument("Invalid IVFFlat nprobe");
    }
    
    std::vector<std::pair<double, std::size_t>> distances;
    for (int c = 0; c < centers.rows; ++c) {
        std::vector<double> center(query.size());
        for (std::size_t j = 0; j < query.size(); ++j) {
            center[j] = static_cast<double>(centers.at<float>(c, static_cast<int>(j)));
        }
        double distance = euclidean_distance(query, center);
        distances.push_back({distance, static_cast<std::size_t>(c)});
    }
    // Break equal distances by cluster ID.
    std::sort(distances.begin(), distances.end());

    std::vector<std::size_t> nearest_clusters;

    for (int i = 0; i < nprobe; ++i) {
        nearest_clusters.push_back(distances[static_cast<std::size_t>(i)].second);
    }

    return nearest_clusters;
}

std::vector<std::size_t> collect_candidates(const std::vector<std::size_t>& nearest_clusters, const std::vector<std::vector<std::size_t>>& inverted_lists) {
    std::vector<std::size_t> candidates;
    for (std::size_t cluster_id : nearest_clusters) {
        if (cluster_id >= inverted_lists.size()) {
            throw std::invalid_argument("Invalid IVFFlat cluster index");
        }
        const auto& list = inverted_lists[cluster_id];
        for (std::size_t database_index : list) {
            candidates.push_back(database_index);
        }
    }
    return candidates;

}

std::vector<RankedResult> rank_ivfflat_candidates(const std::vector<double>& query, const std::vector<std::vector<double>>& database, const std::vector<std::size_t>& candidates, std::size_t top_k) {
    std::vector<RankedResult> results;
    for (std::size_t candidate_index : candidates) {
        if (candidate_index >= database.size()) {
            throw std::invalid_argument("Invalid IVFFlat candidate index");
        }
        double distance = euclidean_distance(query, database[candidate_index]);
        results.push_back({candidate_index, distance});
    }
    std::sort(results.begin(), results.end(), [](const RankedResult& a, const RankedResult& b) {
        if (a.distance == b.distance) return a.index < b.index;
        return a.distance < b.distance;
    });
    if (results.size() > top_k) {
        results.resize(top_k);
    }
    return results;
}

std::vector<RankedResult> ivfflat_search(const std::vector<double>& query, const std::vector<std::vector<double>>& database, const cv::Mat& centers, const std::vector<std::vector<std::size_t>>& inverted_lists, int nprobe, std::size_t top_k) {
    auto nearest_clusters = find_nearest_clusters(query, centers, nprobe);
    auto candidates = collect_candidates(nearest_clusters, inverted_lists);
    return rank_ivfflat_candidates(query, database, candidates, top_k);
}

}
