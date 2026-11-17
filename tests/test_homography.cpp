#include "image_search/homography.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>

namespace {

cv::Point2d project(const cv::Matx33d& H, const cv::Point2d& point) {
    const auto p = H * cv::Vec3d(point.x, point.y, 1.0);
    assert(std::isfinite(p[2]) && std::abs(p[2]) > 1e-12);
    return {p[0] / p[2], p[1] / p[2]};
}

// Check predicted positions, since H and any nonzero multiple represent
// the same transformation. Check unseen points as well as fitted ones.
void check_known_homography(const cv::Matx33d& expected,
                            const std::vector<cv::Point2d>& points) {
    std::vector<image_search::PointMatch> matches;
    for (const auto& point : points) {
        matches.push_back({point, project(expected, point)});
    }
    const auto estimated = image_search::estimate_homography_dlt(matches);
    assert(estimated);
    for (const auto& point : points) {
        assert(cv::norm(project(*estimated, point) - project(expected, point)) < 1e-7);
    }
    for (const cv::Point2d point : {cv::Point2d(17, 29), cv::Point2d(61, 43)}) {
        assert(cv::norm(project(*estimated, point) - project(expected, point)) < 1e-7);
    }
}

} // namespace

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

    using image_search::estimate_homography_dlt;
    const std::vector<cv::Point2d> corners{{10, 20}, {90, 20}, {90, 80}, {10, 80}};
    check_known_homography(cv::Matx33d::eye(), corners);
    check_known_homography(cv::Matx33d(1, 0, 20, 0, 1, 10, 0, 0, 1), corners);

    const cv::Matx33d perspective(1.1, 0.2, 20,
                                -0.1, 0.9, 10,
                                0.001, -0.002, 1);
    check_known_homography(perspective, corners);

    // Refit accepts more than four matches, including a collinear triple.
    auto refit_points = corners;
    refit_points.insert(refit_points.end(), {{50, 20}, {40, 45}, {60, 65}, {20, 60}});
    check_known_homography(perspective, refit_points);

    // A valid invertible H need not have a nonzero bottom-right element.
    check_known_homography(cv::Matx33d(1, 0, 2, 0, 1, 3, 0.01, 0.02, 0), corners);

    assert(!estimate_homography_dlt({}));
    auto too_few = valid;
    too_few.pop_back();
    assert(!estimate_homography_dlt(too_few));
    auto invalid = valid;
    invalid[1].query = invalid[0].query;
    assert(!estimate_homography_dlt(invalid));
    invalid = valid;
    invalid[0].candidate.y = std::numeric_limits<double>::quiet_NaN();
    assert(!estimate_homography_dlt(invalid));

    // Larger degenerate sets must fail too, without the four-point helper.
    std::vector<PointMatch> line_matches;
    for (int i = 0; i < 6; ++i) {
        line_matches.push_back({{double(i), 0}, {double(i) + 20, 10}});
    }
    assert(!estimate_homography_dlt(line_matches));

    // A transformation collapsing the plane onto a line is singular.
    std::vector<PointMatch> collapsed_matches;
    for (const auto& point : refit_points) {
        collapsed_matches.push_back({point, {point.x + 20, 10}});
    }
    assert(!estimate_homography_dlt(collapsed_matches));

    // Noisy refit: a least-squares solution need not have an exact nullspace.
    std::vector<PointMatch> noisy_matches;
    for (std::size_t i = 0; i < refit_points.size(); ++i) {
        auto target = project(perspective, refit_points[i]);
        target.x += (i % 2 == 0 ? 0.01 : -0.01);
        target.y += (i % 3 == 0 ? 0.01 : -0.01);
        noisy_matches.push_back({refit_points[i], target});
    }
    const auto noisy_H = estimate_homography_dlt(noisy_matches);
    assert(noisy_H);
    for (const auto& point : refit_points) {
        assert(cv::norm(project(*noisy_H, point) - project(perspective, point)) < 0.1);
    }

    std::cout << "Point normalization, degeneracy and homography DLT tests passed\n";
}
