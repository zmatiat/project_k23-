#pragma once
#include <vector>

namespace image_search {

    std::vector<std::vector<double>> split_vectors(const std::vector<double>& vectors, int M);
}