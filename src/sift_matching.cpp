#include "image_search/sift_matching.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace image_search {
namespace {

constexpr int kDescriptorSize = 128;
constexpr int kQueryBlockRows = 64;
constexpr int kCandidateBlockRows = 512;

void validate_features(const SiftFeatures& features) {
    const auto& descriptors = features.descriptors;
    if (features.keypoints.size() != static_cast<std::size_t>(descriptors.rows)) {
        throw std::invalid_argument("Keypoints and descriptor rows must correspond");
    }
    if (descriptors.empty()) {
        return;
    }
    if (descriptors.dims != 2 || descriptors.type() != CV_32F || descriptors.cols != 128 || !cv::checkRange(descriptors)) {
        throw std::invalid_argument("Expected finite CV_32F SIFT descriptors with 128 columns");
    }
    for (const auto& keypoint : features.keypoints) {
        if (!std::isfinite(keypoint.pt.x) || !std::isfinite(keypoint.pt.y)) {
            throw std::invalid_argument("Keypoint coordinates must be finite");
        }
    }
}

Eigen::MatrixXd descriptor_matrix(const cv::Mat& descriptors) {
    Eigen::MatrixXd result(descriptors.rows, kDescriptorSize);
    for (int i = 0; i < descriptors.rows; ++i) {
        // Read each row separately: an OpenCV ROI need not be contiguous.
        const float* row = descriptors.ptr<float>(i);
        for (int k = 0; k < kDescriptorSize; ++k) {
            result(i, k) = static_cast<double>(row[k]);
        }
    }
    return result;
}

double squared_distance(const float* query, const float* candidate) {
    double result = 0.0;
    for (int k = 0; k < kDescriptorSize; ++k) {
        const double difference = static_cast<double>(query[k]) - static_cast<double>(candidate[k]);
        result += difference * difference;
    }
    return result;
}

} // namespace

std::vector<PointMatch> match_sift(const SiftFeatures& query, const SiftFeatures& candidate, double rho) {
    if (!std::isfinite(rho) || rho <= 0.0 || rho >= 1.0) {
        throw std::invalid_argument("Lowe ratio rho must be between 0 and 1");
    }
    validate_features(query);
    validate_features(candidate);

    std::vector<PointMatch> matches;
    if (query.descriptors.empty() || candidate.descriptors.rows < 2) {
        return matches;
    }
    matches.reserve(query.descriptors.rows);

    const Eigen::MatrixXd query_descriptors = descriptor_matrix(query.descriptors);
    const Eigen::MatrixXd candidate_descriptors = descriptor_matrix(candidate.descriptors);
    const Eigen::VectorXd query_norms = query_descriptors.rowwise().squaredNorm();
    const Eigen::VectorXd candidate_norms = candidate_descriptors.rowwise().squaredNorm();
    const double rho_squared = rho * rho;

    // A conservative rounding allowance for 128-component double sums/products.
    // The norm identity can lose precision when descriptors are almost equal.
    constexpr double roundoff_factor = (8 * kDescriptorSize + 32) * std::numeric_limits<double>::epsilon();
    Eigen::MatrixXd dot_products;

    for (int query_start = 0; query_start < query.descriptors.rows; query_start += kQueryBlockRows) {
        const int query_rows = std::min(kQueryBlockRows, query.descriptors.rows - query_start);
        std::array<double, kQueryBlockRows> best_squared;
        std::array<double, kQueryBlockRows> second_squared;
        std::array<int, kQueryBlockRows> best_indices;
        best_squared.fill(std::numeric_limits<double>::infinity());
        second_squared.fill(std::numeric_limits<double>::infinity());
        best_indices.fill(-1);

        for (int candidate_start = 0; candidate_start < candidate.descriptors.rows; candidate_start += kCandidateBlockRows) {
            const int candidate_rows = std::min(kCandidateBlockRows, candidate.descriptors.rows - candidate_start);

            // Exhaustive distances: ||q-c||^2 = ||q||^2 + ||c||^2 - 2*q.c.
            // Blocks limit the dot-product matrix to 64*512 doubles (256 KiB).
            dot_products.noalias() = query_descriptors.middleRows(query_start, query_rows)
                * candidate_descriptors.middleRows(candidate_start, candidate_rows).transpose();

            for (int i = 0; i < query_rows; ++i) {
                const int query_index = query_start + i;
                const float* query_descriptor = query.descriptors.ptr<float>(query_index);
                for (int j = 0; j < candidate_rows; ++j) {
                    const int candidate_index = candidate_start + j;
                    const double norms = query_norms(query_index) + candidate_norms(candidate_index);
                    const double dot = dot_products(i, j);
                    const double estimated_squared = norms - 2.0 * dot;
                    const double roundoff = roundoff_factor * (norms + 2.0 * std::abs(dot));

                    // Only a possible top-two neighbor needs a direct distance.
                    // Recomputing it preserves the original tie/strict Lowe decisions,
                    // including cancellation near zero or near the ratio threshold.
                    if (estimated_squared > second_squared[i] + roundoff) {
                        continue;
                    }
                    const double distance_squared = squared_distance(
                        query_descriptor, candidate.descriptors.ptr<float>(candidate_index));
                    if (distance_squared < best_squared[i]) {
                        second_squared[i] = best_squared[i];
                        best_squared[i] = distance_squared;
                        best_indices[i] = candidate_index;
                    } else if (distance_squared < second_squared[i]) {
                        // Distinct rows at the same distance still count as two neighbors.
                        second_squared[i] = distance_squared;
                    }
                }
            }
        }

        // Squaring d1 < rho*d2 also squares rho. Strict comparison rejects ties.
        for (int i = 0; i < query_rows; ++i) {
            if (best_squared[i] < rho_squared * second_squared[i]) {
                const auto query_index = static_cast<std::size_t>(query_start + i);
                const auto candidate_index = static_cast<std::size_t>(best_indices[i]);
                matches.push_back({
                    query.keypoints[query_index].pt,
                    candidate.keypoints[candidate_index].pt,
                    query_index,
                    candidate_index
                });
            }
        }
    }
    return matches;
}

} // namespace image_search
