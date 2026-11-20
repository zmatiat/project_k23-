#include "image_search/homography_evaluation.hpp"

#include <array>
#include <cmath>
#include <fstream>
#include <limits>

namespace image_search {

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
        sum += cv::norm(estimated_point - ground_point);
    }
    return sum / 4.0;
}

} // namespace image_search
