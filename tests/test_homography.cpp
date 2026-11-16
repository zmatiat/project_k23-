#include "image_search/homography.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>

int main() {
    using image_search::normalize_points;
    // Unequal radii distinguish mean distance from RMS distance.
    const std::vector<cv::Point2d> points{{10, 20}, {14, 20}, {14, 26}, {10, 22}};
    const auto normalized = normalize_points(points);
    assert(normalized);

    cv::Point2d centroid(0, 0);
    double mean_distance = 0;
    for (std::size_t i = 0; i < points.size(); ++i) {
        const auto& point = normalized->points[i];
        centroid += point;
        mean_distance += std::hypot(point.x, point.y);
        const auto projected = normalized->transform
                             * cv::Vec3d(points[i].x, points[i].y, 1);
        assert(std::abs(projected[0] - point.x) < 1e-12);
        assert(std::abs(projected[1] - point.y) < 1e-12);
    }
    centroid *= 1.0 / points.size();
    mean_distance /= points.size();
    assert(std::hypot(centroid.x, centroid.y) < 1e-12);
    assert(std::abs(mean_distance - std::sqrt(2.0)) < 1e-12);

    assert(!normalize_points({}));
    assert(!normalize_points({{3, 4}, {3, 4}, {3, 4}, {3, 4}}));
    assert(!normalize_points({{0, 0}, {std::numeric_limits<double>::infinity(), 1}}));
    std::cout << "Point normalization tests passed\n";
}
