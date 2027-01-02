#pragma once

#include <opencv2/core.hpp>
#include <optional>
#include <cstddef>

namespace image_search {

std::optional<cv::Matx33d> read_ground_truth_homography(
    const char* homography_file);

bool is_valid_homography(const cv::Matx33d& homography);

double project_corner_error(
    const cv::Matx33d& estimated,
    const cv::Matx33d& ground_truth,
    int image_width,
    int image_height,
    bool& finite);

// H maps query -> candidate. Invalid estimates have no corner error.
std::optional<double> evaluate_homography(
    const cv::Matx33d& estimated, int final_inliers,
    const cv::Matx33d& ground_truth, cv::Size query_size);

// Record all relevant pairs, with nullopt for unretrieved/failed estimates.
// A full 23-query split has 115 pairs in both rate denominators.
class HomographyMetrics {
public:
    void add_pair(std::optional<double> corner_error);
    void add_pair(bool homography_valid, std::optional<double> corner_error);
    std::size_t relevant_pairs() const { return relevant_pairs_; }
    std::size_t valid_pairs() const { return valid_pairs_; }
    std::size_t accurate_pairs_5px() const { return accurate_pairs_5px_; }
    double valid_rate() const;
    double accurate_rate_5px() const;
    std::optional<double> mean_corner_error() const;

private:
    std::size_t relevant_pairs_ = 0;
    std::size_t valid_pairs_ = 0;
    std::size_t accurate_pairs_5px_ = 0;
    std::size_t corner_error_pairs_ = 0;
    double mean_corner_error_ = 0.0;
};

} // namespace image_search
