#include "image_search/matcher_evaluation.hpp"

#include "image_search/homography_evaluation.hpp"

#include <cmath>
#include <stdexcept>

namespace image_search {
namespace {

//project a source point through H . 
bool project(const cv::Matx33d& H, const cv::Point2d& source,
             cv::Point2d& destination) {
    const cv::Vec3d point = H * cv::Vec3d(source.x, source.y, 1.0);
    if (!std::isfinite(point[0]) || !std::isfinite(point[1]) ||
        !std::isfinite(point[2])) {
        return false;
    }

    const double point_norm = std::hypot(std::hypot(source.x, source.y), 1.0);
    const double row_norm = std::hypot(
        std::hypot(H(2, 0), H(2, 1)), H(2, 2));
    if (!std::isfinite(row_norm) || row_norm == 0.0 ||
        std::abs(point[2]) <= 1e-12 * row_norm * point_norm) {
        return false;
    }

    destination = {point[0] / point[2], point[1] / point[2]};
    return std::isfinite(destination.x) && std::isfinite(destination.y);
}

} // namespace

FixedPairMetrics evaluate_fixed_pair(
    const std::vector<PointMatch>& matches, double match_ms,
    const RansacResult& ransac, double ransac_ms,
    const cv::Matx33d& ground_truth, cv::Size query_size, double tau) {
    if (!std::isfinite(match_ms) || match_ms < 0.0 ||
        !std::isfinite(ransac_ms) || ransac_ms < 0.0) {
        throw std::invalid_argument("Matcher and RANSAC times must be finite and nonnegative");
    }
    if (!std::isfinite(tau) || tau <= 0.0) {
        throw std::invalid_argument("Ground-truth match threshold must be positive and finite");
    }
    if (ransac.success &&
        (ransac.inliers_count < 4 ||
         static_cast<std::size_t>(ransac.inliers_count) > matches.size())) {
        throw std::invalid_argument("Successful RANSAC result has an invalid inlier count");
    }

    FixedPairMetrics metrics;
    metrics.match_count = matches.size();
    metrics.match_ms = match_ms;
    metrics.ransac_ms = ransac_ms;
    //h_gt used only to evaluate matches , does not participate in ransac 
    //tau is measured in pixels 
    for (const auto& match : matches) {
        cv::Point2d projected;
        if (project(ground_truth, match.query, projected) &&
            std::hypot(projected.x - match.candidate.x,
                       projected.y - match.candidate.y) < tau) {
            ++metrics.ground_truth_match_count;
        }
    }
    //homography validity is seperate from corner error availability 
    //so a valid h can still have an error that is undefined if the projected corners are invalid or infinite
    metrics.homography_valid =
        ransac.success && ransac.inliers_count >= 4 &&
        is_valid_homography(ransac.H);
    if (metrics.homography_valid) {
        metrics.final_inliers = ransac.inliers_count;
        //inlier fraction is undefined when the estimated homography is invalid or when there are no matches to evaluate
        if (!matches.empty()) {
            metrics.inlier_fraction =
                static_cast<double>(metrics.final_inliers) /
                static_cast<double>(matches.size());
        }
        metrics.corner_error = evaluate_homography(
            ransac.H, metrics.final_inliers, ground_truth, query_size);
    }
    //the gt match fraction deoends on matches not on 
    if (!matches.empty()) {
        metrics.ground_truth_match_fraction =
            static_cast<double>(metrics.ground_truth_match_count) /
            static_cast<double>(matches.size());
    }
    //pair succeeds when corner error is defined amd strictly below 5px
    metrics.success = metrics.corner_error && *metrics.corner_error < 5.0;
    return metrics;
}

FixedSplitMetrics summarize_fixed_pairs(
    const std::vector<FixedPairMetrics>& pairs) {
    FixedSplitMetrics summary;
    summary.pair_count = pairs.size();
    if (pairs.empty()) return summary;

    double ground_truth_fraction_sum = 0.0;
    double inlier_fraction_sum = 0.0;
    double corner_error_sum = 0.0;
    std::size_t ground_truth_fraction_count = 0;
    std::size_t inlier_fraction_count = 0;
    std::size_t corner_error_count = 0;
    for (const auto& pair : pairs) {
        if (pair.homography_valid) ++summary.valid_homography_count;
        if (pair.success) {
            if (!pair.homography_valid || !pair.corner_error ||
                *pair.corner_error >= 5.0) {
                throw std::invalid_argument("Successful fixed pair has inconsistent geometry");
            }
            ++summary.success_count;
        }
        //each mean is computed only over pairs that have a defined value
        if (pair.ground_truth_match_fraction) {
            ground_truth_fraction_sum += *pair.ground_truth_match_fraction;
            ++ground_truth_fraction_count;
        }
        if (pair.inlier_fraction) {
            if (!pair.homography_valid) {
                throw std::invalid_argument("Invalid homography cannot have an inlier fraction");
            }
            inlier_fraction_sum += *pair.inlier_fraction;
            ++inlier_fraction_count;
        }
        if (pair.corner_error) {
            if (!pair.homography_valid) {
                throw std::invalid_argument("Invalid homography cannot have a corner error");
            }
            corner_error_sum += *pair.corner_error;
            ++corner_error_count;
        }
    }
    //rates use all pairs (including failed estimates)
    const double denominator = static_cast<double>(pairs.size());
    summary.valid_homography_rate =
        static_cast<double>(summary.valid_homography_count) / denominator;
    summary.success_rate = static_cast<double>(summary.success_count) / denominator;
    if (ground_truth_fraction_count) {
        summary.mean_ground_truth_match_fraction =
            ground_truth_fraction_sum /
            static_cast<double>(ground_truth_fraction_count);
    }
    if (inlier_fraction_count) {
        summary.mean_inlier_fraction =
            inlier_fraction_sum / static_cast<double>(inlier_fraction_count);
    }
    if (corner_error_count) {
        summary.mean_corner_error =
            corner_error_sum / static_cast<double>(corner_error_count);
    }
    return summary;
}

} // namespace image_search
