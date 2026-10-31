#pragma once
#include <vector>
#include <opencv2/core.hpp> 
#include "image_search/ranking.hpp"

namespace image_search {
    // Computes residuals: database vector minus its IVF center
    std::vector<std::vector<double>> build_ivfpq_residuals(const std::vector<std::vector<double>>& database, const cv::Mat& ivf_centers, const std::vector<std::vector<std::size_t>>& inverted_lists);

    std::vector<std::vector<double>> split_vectors(const std::vector<double>& vectors, int M);

    std::vector<std::vector<std::vector<double>>> build_pq_subspaces(const std::vector<std::vector<double>>& database, int M);

    std::vector<cv::Mat> train_pq_codebooks(const std::vector<std::vector<std::vector<double>>>& subspaces, int codebook_size, unsigned seed);

    std::vector<std::size_t> encode_pq_vector(const std::vector<double>& vector, const std::vector<cv::Mat>& codebooks); 

    std::vector<std::vector<std::size_t>> encode_pq_database(const std::vector<std::vector<double>>& database, const std::vector<cv::Mat>& codebooks);

    double pq_distance(const std::vector<double>& query, const std::vector<std::size_t>& code, const std::vector<cv::Mat>& codebooks);  

    std::vector<RankedResult> rank_ivfpq_candidates(const std::vector<double>& query, const std::vector<std::vector<std::size_t>>& database_codes, const std::vector<std::size_t>& candidates, const std::vector<cv::Mat>& codebooks, std::size_t top_k);

    std::vector<RankedResult> ivfpq_search(const std::vector<double>& query, const std::vector<std::vector<std::size_t>>& database_codes, const cv::Mat& ivf_centers, const std::vector<std::vector<std::size_t>>& inverted_lists, const std::vector<cv::Mat>& codebooks, int nprobe, std::size_t top_k);

}