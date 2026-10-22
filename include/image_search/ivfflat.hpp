#pragma once
#include <opencv2/core.hpp>
#include <vector>

namespace image_search {
cv::Mat build_ivfflat_centers(const std::vector<std::vector<double>>& database, int kclusters, unsigned seed);
}