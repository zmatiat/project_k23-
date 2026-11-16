#include "image_search/homography.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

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

} // namespace image_search
