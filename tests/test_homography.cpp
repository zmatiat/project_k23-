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
    using image_search::PointMatch;
    using image_search::is_degenerate_sample;

    // A square mapped by translation is a valid minimal sample.
    const std::vector<PointMatch> valid{
        {{0, 0}, {20, 10}},
        {{10, 0}, {30, 10}},
        {{10, 10}, {30, 20}},
        {{0, 10}, {20, 20}}
    };
    assert(!is_degenerate_sample(valid));

    // Test each failure in both images independently.
    for (bool query_side : {true, false}) {
        auto repeated = valid;
        auto nearly_repeated = valid;
        auto collinear = valid;
        auto nearly_collinear = valid;
        auto non_finite = valid;

        if (query_side) {
            repeated[1].query = repeated[0].query;
            nearly_repeated[1].query = cv::Point2d(1e-10, 0);
            collinear[2].query = cv::Point2d(20, 0);
            nearly_collinear[2].query = cv::Point2d(20, 1e-6);
            non_finite[0].query.x = std::numeric_limits<double>::quiet_NaN();
        } else {
            repeated[1].candidate = repeated[0].candidate;
            nearly_repeated[1].candidate = cv::Point2d(20 + 1e-10, 10);
            collinear[2].candidate = cv::Point2d(40, 10);
            nearly_collinear[2].candidate = cv::Point2d(40, 10 + 1e-6);
            non_finite[0].candidate.x = std::numeric_limits<double>::infinity();
        }
        assert(is_degenerate_sample(repeated));
        assert(is_degenerate_sample(nearly_repeated));
        assert(is_degenerate_sample(collinear));
        assert(is_degenerate_sample(nearly_collinear));
        assert(is_degenerate_sample(non_finite));
    }

    // This helper accepts exactly four matches, not a refit set.
    assert(is_degenerate_sample({}));
    auto wrong_size = valid;
    wrong_size.pop_back();
    assert(is_degenerate_sample(wrong_size));
    wrong_size = valid;
    wrong_size.push_back({{5, 5}, {25, 15}});
    assert(is_degenerate_sample(wrong_size));

    // Classification should survive changes in coordinate scale and origin.
    auto transformed = valid;
    for (auto& match : transformed) {
        match.query = match.query * 100.0 + cv::Point2d(1000, -2000);
        match.candidate = match.candidate * 0.1 + cv::Point2d(-30, 50);
    }
    assert(!is_degenerate_sample(transformed));

    std::cout << "Point normalization and degeneracy tests passed\n";
}
