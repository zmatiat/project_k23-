#include "image_search/homography.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <Eigen/Dense>
#include <Eigen/SVD>

namespace image_search {

std::optional<NormalizedPoints> normalize_points(
    const std::vector<cv::Point2d>& points) {
    if (points.empty()) {
        return std::nullopt;
    }

    // Divide before adding to reduce the risk of overflowing the sum.
    const double count = static_cast<double>(points.size());
    cv::Point2d centroid(0.0, 0.0);
    double coordinate_scale = 1.0;
    for (const auto& point : points) {
        if (!std::isfinite(point.x) || !std::isfinite(point.y)) {
            return std::nullopt;
        }
        centroid.x += point.x / count;
        centroid.y += point.y / count;
        coordinate_scale = std::max({coordinate_scale, std::abs(point.x), std::abs(point.y)});
    }

    // Use the mean distance, not the root mean squared distance.
    double mean_distance = 0.0;
    for (const auto& point : points) {
        mean_distance += std::hypot(point.x - centroid.x,point.y - centroid.y) / count;
    }

    // Avoid division by zero or a spread below coordinate precision.
    const double tolerance = std::numeric_limits<double>::epsilon() * coordinate_scale;
    if (!std::isfinite(mean_distance) || mean_distance <= tolerance) {
        return std::nullopt;
    }

    const double scale = std::sqrt(2.0) / mean_distance;
    NormalizedPoints result;
    result.transform = cv::Matx33d(
        scale, 0.0, -scale * centroid.x,
        0.0, scale, -scale * centroid.y,
        0.0, 0.0, 1.0
    );
    for (double value : result.transform.val) {
        if (!std::isfinite(value)) {
            return std::nullopt;
        }
    }

    result.points.reserve(points.size());
    for (const auto& point : points) {
        // Equivalent to applying T, with subtraction before multiplication.
        const cv::Point2d normalized(scale * (point.x - centroid.x), scale * (point.y - centroid.y));
        if (!std::isfinite(normalized.x) || !std::isfinite(normalized.y)) {
            return std::nullopt;
        }
        result.points.push_back(normalized);
    }
    return result;
}

bool is_degenerate_sample(const std::vector<PointMatch>& matches) {
    if (matches.size() != 4) {
        return true; 
    }

    std::vector<cv::Point2d> query_points;
    std::vector<cv::Point2d> candidate_points;

    for (const auto& match : matches) {
        query_points.push_back(match.query);
        candidate_points.push_back(match.candidate);
    }

    // Normalization also rejects non-finite or collapsed inputs.
    const auto query = normalize_points(query_points);
    const auto candidate = normalize_points(candidate_points);

    if (!query || !candidate) {
        return true;
    }

    const auto degenerate_points = [](const std::vector<cv::Point2d>& points) {
        constexpr double duplicate_tolerance = 1e-8;
        constexpr double collinear_tolerance = 1e-4;

        //Reject identical or nearly identical normalized points.
        for (std::size_t i = 0; i < points.size(); ++i) {
            for (std::size_t j = i + 1; j < points.size(); ++j) {
                const double distance = std::hypot(points[i].x - points[j].x, points[i].y - points[j].y);

                if (distance < duplicate_tolerance) {
                    return true;
                }
            }
        }

        // Examine every triple: four triples for four points. 
        for (std::size_t i = 0; i < points.size(); ++i) {
            for (std::size_t j = i + 1; j < points.size(); ++j) {
                for (std::size_t k = j + 1; k < points.size(); ++k) {
                    const auto ab = points[j] - points[i];
                    const auto ac = points[k] - points[i];
                    const auto bc = points[k] - points[j];

                    const double cross = ab.x * ac.y - ab.y * ac.x;

                    // L² is the largest squared side length.
                    const double largest_side_squared = std::max({ab.dot(ab), ac.dot(ac), bc.dot(bc)});
                    
                    if (largest_side_squared == 0.0) {
                        return true; 
                    }

                    const double eta = std::abs(cross) / largest_side_squared;

                    if (eta < collinear_tolerance) {
                        return true; 
                    }
                }
            }
        }

        return false;
    };

    // Degeneracy in either image invalidates the sample.
    return degenerate_points(query->points) || degenerate_points(candidate->points);
}

std::optional<cv::Matx33d> estimate_homography_dlt(const std::vector<PointMatch>& matches) {
    if (matches.size() < 4) {
        return std::nullopt;
    }

    // The minimal sample must not contain a degenerate configuration.
    if (matches.size() == 4 && is_degenerate_sample(matches)) {
        return std::nullopt;
    }

    std::vector<cv::Point2d> query_points;
    std::vector<cv::Point2d> candidate_points;

    query_points.reserve(matches.size());
    candidate_points.reserve(matches.size());

    // Preserve correspondence: query_points[i] matches candidate_points[i].
    for (const auto& match : matches) {
        query_points.push_back(match.query);
        candidate_points.push_back(match.candidate);
    }

    // Each image needs its own normalization transform.
    const auto query_normalized = normalize_points(query_points);
    const auto candidate_normalized = normalize_points(candidate_points);

    if (!query_normalized || !candidate_normalized) {
        return std::nullopt;
    }
    
    const Eigen::Index count = static_cast<Eigen::Index>(matches.size());

    // Each correspondence contributes two equations, stored as doubles.
    Eigen::MatrixXd A = Eigen::MatrixXd::Zero(2 * count, 9);

    for (Eigen::Index i = 0; i < count; ++i) {
        const auto& source = query_normalized->points[i];
        const auto& target = candidate_normalized->points[i];

        const double x = source.x;
        const double y = source.y;
        const double u = target.x;
        const double v = target.y;

        // First equation:
        // -x*h11 - y*h12 - h13 + u*x*h31 + u*y*h32 + u*h33 = 0
        A.row(2 * i) << -x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u;

        // Second equation:
        // -x*h21 - y*h22 - h23 + v*x*h31 + v*y*h32 + v*h33 = 0
        A.row(2 * i + 1) << 0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v;
    }

    // Compute SVD directly on A. Full V includes the ninth nullspace
    // direction even when four matches produce an 8x9 matrix.
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(A, Eigen::ComputeFullV);
    if (svd.info() != Eigen::Success) {
        return std::nullopt;
    }

    // The final column of V minimizes ||A*h|| subject to ||h|| = 1.
    const Eigen::VectorXd h = svd.matrixV().col(8);

    // Reshape by rows, matching the coefficient order in A.
    Eigen::Matrix3d Hn;
    Hn << h(0), h(1), h(2), h(3), h(4), h(5), h(6), h(7), h(8);
    
    if (!Hn.allFinite()) {
        return std::nullopt;
    }

    // Temporary: rank checks, denormalization and H validation come next.
    return std::nullopt;

}

} // namespace image_search
