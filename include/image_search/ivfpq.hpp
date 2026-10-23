#pragma once
#include <vector>

namespace image_search {

    std::vector<std::vector<double>> split_vectors(const std::vector<double>& vectors, int M);

    std::vector<std::vector<std::vector<double>>> build_pq_subspaces(const std::vector<std::vector<double>>& database, int M);


}