#include "image_search/ivfflat.hpp"
#include "image_search/kmeans.hpp"
#include "image_search/distance.hpp"
#include <limits>
#include <stdexcept>

namespace image_search {

cv::Mat build_ivfflat_centers(const std::vector<std::vector<double>>& database, int kclusters, unsigned seed) {
    if (database.empty()) {
        throw std::invalid_argument("IVFFlat database is empty");
    }
    const std::size_t dims = database[0].size();
    if (dims == 0) {
        throw std::invalid_argument("IVFFlat vectors have zero dimension");
    }

    cv::Mat data(static_cast<int>(database.size()), static_cast<int>(dims), CV_32F);

    for (std::size_t i = 0; i < database.size(); ++i) {
        if (database[i].size() != dims) {
            throw std::invalid_argument("All IVFFlat vectors must have the same dimension");
        }

        for (std::size_t j = 0; j < dims; ++j) {
            data.at<float>(static_cast<int>(i), static_cast<int>(j)) = static_cast<float>(database[i][j]);
        }
    }
    return image_search::train_kmeans(data, kclusters, seed, 50);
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
}