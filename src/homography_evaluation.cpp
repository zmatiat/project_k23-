#include "image_search/homography_evaluation.hpp"

#include <array>
#include <cmath>
#include <fstream>
#include <limits>
#include <algorithm>
#include <stdexcept>
#include <Eigen/SVD>

namespace image_search {
namespace {

// Normalize before testing invertibility so the test is scale independent.
std::optional<cv::Matx33d> normalized_valid_homography(const cv::Matx33d& H) {
    double scale = 0.0;
    for (double value : H.val) {
        if (!std::isfinite(value)) return std::nullopt;
        scale = std::max(scale, std::abs(value));
    }
    if (scale == 0.0) return std::nullopt;
    cv::Matx33d normalized;
    Eigen::Matrix3d matrix;
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            matrix(row, col) = normalized(row, col) = H(row, col) / scale;
        }
    }
    const Eigen::JacobiSVD<Eigen::Matrix3d> svd(matrix);
    const auto& values = svd.singularValues();
    if (svd.info() != Eigen::Success || !values.allFinite() || values(0) <= 0.0 ||
        values(2) / values(0) <= 1e-12) {
        return std::nullopt;
    }
    return normalized;
}

} // namespace

bool is_valid_homography(const cv::Matx33d& homography) {
    return normalized_valid_homography(homography).has_value();
}

std::optional<cv::Matx33d> read_ground_truth_homography(
    const char* homography_file) {
    // HPatches stores each ground-truth homography as nine scalar values.
    std::ifstream in(homography_file);
    if (!in.is_open()) {
        return std::nullopt;
    }

    cv::Matx33d homography;
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            if (!(in >> homography(row, col))) {
                return std::nullopt;
            }
        }
    }

    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            if (!std::isfinite(homography(row, col))) {
                return std::nullopt;
            }
        }
    }
    if (!normalized_valid_homography(homography)) return std::nullopt;
    return homography;
}

double project_corner_error(
    const cv::Matx33d& estimated,
    const cv::Matx33d& ground_truth,
    int image_width,
    int image_height,
    bool& finite) {
    if (image_width <= 0 || image_height <= 0) {
        finite = false;
        return std::numeric_limits<double>::infinity();
    }
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            if (!std::isfinite(estimated(row, col)) ||
                !std::isfinite(ground_truth(row, col))) {
                finite = false;
                return std::numeric_limits<double>::infinity();
            }
        }
    }
    const std::array<cv::Point2d, 4> corners{
        cv::Point2d(0.0, 0.0),
        cv::Point2d(image_width, 0.0),
        cv::Point2d(image_width, image_height),
        cv::Point2d(0.0, image_height)
    };

    double sum = 0.0;
    finite = true;
    for (const cv::Point2d& corner : corners) {
        //Compare estimated and ground-truth projections in the second image.
        const cv::Point3d estimated_homogeneous =
            cv::Point3d(
                estimated(0, 0) * corner.x + estimated(0, 1) * corner.y + estimated(0, 2),
                estimated(1, 0) * corner.x + estimated(1, 1) * corner.y + estimated(1, 2),
                estimated(2, 0) * corner.x + estimated(2, 1) * corner.y + estimated(2, 2));
        const cv::Point3d ground_homogeneous =
            cv::Point3d(
                ground_truth(0, 0) * corner.x + ground_truth(0, 1) * corner.y + ground_truth(0, 2),
                ground_truth(1, 0) * corner.x + ground_truth(1, 1) * corner.y + ground_truth(1, 2),
                ground_truth(2, 0) * corner.x + ground_truth(2, 1) * corner.y + ground_truth(2, 2));

        constexpr double eps = 1e-12;
        const double estimated_point_norm =
            std::hypot(std::hypot(corner.x, corner.y), 1.0);
        const double estimated_row_norm =
            std::hypot(std::hypot(
                estimated(2, 0), estimated(2, 1)),
                estimated(2, 2));
        const double ground_row_norm =
            std::hypot(std::hypot(
                ground_truth(2, 0), ground_truth(2, 1)),
                ground_truth(2, 2));

        if (!std::isfinite(estimated_homogeneous.z) ||
            std::abs(estimated_homogeneous.z) <=
                eps * estimated_row_norm * estimated_point_norm ||
            !std::isfinite(ground_homogeneous.z) ||
            std::abs(ground_homogeneous.z) <=
                eps * ground_row_norm * estimated_point_norm) {
            finite = false;
            return std::numeric_limits<double>::infinity();
        }

        const cv::Point2d estimated_point(
            estimated_homogeneous.x / estimated_homogeneous.z,
            estimated_homogeneous.y / estimated_homogeneous.z);
        const cv::Point2d ground_point(
            ground_homogeneous.x / ground_homogeneous.z,
            ground_homogeneous.y / ground_homogeneous.z);

        if (!std::isfinite(estimated_point.x) || !std::isfinite(estimated_point.y) ||
            !std::isfinite(ground_point.x) || !std::isfinite(ground_point.y)) {
            finite = false;
            return std::numeric_limits<double>::infinity();
        }
        const double distance = std::hypot(estimated_point.x - ground_point.x,
                                           estimated_point.y - ground_point.y);
        if (!std::isfinite(distance)) {
            finite = false;
            return std::numeric_limits<double>::infinity();
        }
        // Divide before summing to avoid overflow for large finite distances.
        sum += distance / 4.0;
    }
    return sum;
}

std::optional<double> evaluate_homography(
    const cv::Matx33d& estimated, int final_inliers,
    const cv::Matx33d& ground_truth, cv::Size query_size) {
    if (final_inliers < 4) return std::nullopt;
    const auto H = normalized_valid_homography(estimated);
    const auto gt = normalized_valid_homography(ground_truth);
    if (!H || !gt) return std::nullopt;
    bool finite = false;
    const double error = project_corner_error(*H, *gt, query_size.width,
                                             query_size.height, finite);
    if (!finite || !std::isfinite(error)) return std::nullopt;
    return error;
}

void HomographyMetrics::add_pair(std::optional<double> corner_error) {
    add_pair(corner_error.has_value(), corner_error);
}

void HomographyMetrics::add_pair(
    bool homography_valid, std::optional<double> corner_error) {
    if (corner_error && (!std::isfinite(*corner_error) || *corner_error < 0.0)) {
        throw std::invalid_argument("Corner error must be finite and nonnegative, or nullopt");
    }
    if (corner_error && !homography_valid) {
        throw std::invalid_argument("A corner error requires a valid homography");
    }
    ++relevant_pairs_;
    if (homography_valid) ++valid_pairs_;
    if (!corner_error) return;
    ++corner_error_pairs_;
    if (*corner_error < 5.0) ++accurate_pairs_5px_;
    // Failures never contribute zero to this mean.
    mean_corner_error_ += (*corner_error - mean_corner_error_) /
                          static_cast<double>(corner_error_pairs_);
}

double HomographyMetrics::valid_rate() const {
    return relevant_pairs_ ? static_cast<double>(valid_pairs_) / relevant_pairs_ : 0.0;
}

double HomographyMetrics::accurate_rate_5px() const {
    return relevant_pairs_ ? static_cast<double>(accurate_pairs_5px_) / relevant_pairs_ : 0.0;
}

std::optional<double> HomographyMetrics::mean_corner_error() const {
    if (!corner_error_pairs_) return std::nullopt;
    return mean_corner_error_;
}

} // namespace image_search
