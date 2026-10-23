#pragma once
#include <vector>
#include <opencv2/core.hpp> 

namespace image_search {

    std::vector<std::vector<double>> split_vectors(const std::vector<double>& vectors, int M);

    std::vector<std::vector<std::vector<double>>> build_pq_subspaces(const std::vector<std::vector<double>>& database, int M);

    std::vector<cv::Mat> train_pq_codebooks(const std::vector<std::vector<std::vector<double>>>& subspaces, int codebook_size, unsigned seed);

    std::vector<std::size_t> encode_pq_vector(const std::vector<double>& vector, const std::vector<cv::Mat>& codebooks); 

    std::vector<std::vector<std::size_t>> encode_pq_database(const std::vector<std::vector<double>>& database, const std::vector<cv::Mat>& codebooks);

}