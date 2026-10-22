#include "image_search/ivfflat.hpp"
#include "image_search/kmeans.hpp"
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
}