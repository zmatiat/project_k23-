#include "image_search/homography_evaluation.hpp"
#include "image_search/matcher_evaluation.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {

image_search::PointMatch match(double x, double y, double target_x,
                               double target_y) {
    return {{x, y}, {target_x, target_y}, 0, 0};
}

bool close(double left, double right) {
    return std::abs(left - right) < 1e-12;
}

} // namespace

int main() {
    const cv::Matx33d ground_truth(
        1, 0, 2,
        0, 1, -1,
        0, 0, 1);
    const std::vector<image_search::PointMatch> matches{
        match(0, 0, 2, -1),
        match(20, 0, 22, -1),
        match(20, 20, 22, 19),
        match(0, 20, 2, 19),
        match(5, 5, 80, 80)
    };

    image_search::RansacResult valid;
    valid.success = true;
    valid.H = ground_truth;
    valid.inliers_count = 4;
    const auto evaluated = image_search::evaluate_fixed_pair(
        matches, 2.5, valid, 3.5, ground_truth, {100, 100}, 3.0);
    assert(evaluated.match_count == 5);
    assert(evaluated.ground_truth_match_count == 4);
    assert(evaluated.final_inliers == 4);
    assert(evaluated.ground_truth_match_fraction &&
           close(*evaluated.ground_truth_match_fraction, 0.8));
    assert(evaluated.inlier_fraction &&
           close(*evaluated.inlier_fraction, 0.8));
    assert(evaluated.homography_valid && evaluated.corner_error &&
           close(*evaluated.corner_error, 0.0));
    assert(evaluated.success);
    assert(evaluated.match_ms == 2.5 && evaluated.ransac_ms == 3.5);

    image_search::RansacResult failed;
    const auto empty = image_search::evaluate_fixed_pair(
        {}, 0.0, failed, 0.1, ground_truth, {100, 100}, 3.0);
    assert(empty.match_count == 0 && empty.ground_truth_match_count == 0);
    assert(empty.final_inliers == 0);
    assert(!empty.ground_truth_match_fraction && !empty.inlier_fraction);
    assert(!empty.homography_valid && !empty.corner_error && !empty.success);

    const std::vector<image_search::PointMatch> short_matches(
        matches.begin(), matches.begin() + 3);
    const auto short_result = image_search::evaluate_fixed_pair(
        short_matches, 0.2, failed, 0.3, ground_truth, {100, 100}, 3.0);
    assert(short_result.match_count == 3 &&
           short_result.ground_truth_match_count == 3);
    assert(short_result.ground_truth_match_fraction &&
           close(*short_result.ground_truth_match_fraction, 1.0));
    assert(!short_result.inlier_fraction);
    assert(!short_result.homography_valid && !short_result.corner_error &&
           !short_result.success);

    image_search::RansacResult singular = valid;
    singular.H = cv::Matx33d::zeros();
    const auto invalid_homography = image_search::evaluate_fixed_pair(
        matches, 1.0, singular, 1.0, ground_truth, {100, 100}, 3.0);
    assert(!invalid_homography.homography_valid &&
           !invalid_homography.corner_error && !invalid_homography.success);
    assert(invalid_homography.final_inliers == 0 &&
           !invalid_homography.inlier_fraction);

    image_search::RansacResult horizon = valid;
    horizon.H = cv::Matx33d(
        1, 0, 1,
        0, 1, 0,
        1, 0, 0);
    assert(image_search::is_valid_homography(horizon.H));
    const auto unprojectable_corner = image_search::evaluate_fixed_pair(
        matches, 1.0, horizon, 1.0, ground_truth, {100, 100}, 3.0);
    assert(unprojectable_corner.homography_valid &&
           !unprojectable_corner.corner_error &&
           !unprojectable_corner.success);
    assert(unprojectable_corner.final_inliers == 4 &&
           unprojectable_corner.inlier_fraction &&
           close(*unprojectable_corner.inlier_fraction, 0.8));

    image_search::RansacResult inaccurate = valid;
    inaccurate.H(0, 2) += 5.0;
    const auto at_threshold = image_search::evaluate_fixed_pair(
        matches, 1.0, inaccurate, 1.0, ground_truth, {100, 100}, 3.0);
    assert(at_threshold.homography_valid && at_threshold.corner_error &&
           close(*at_threshold.corner_error, 5.0));
    assert(!at_threshold.success);

    auto non_finite_gt = ground_truth;
    non_finite_gt(0, 0) = std::numeric_limits<double>::quiet_NaN();
    const auto undefined_projection = image_search::evaluate_fixed_pair(
        matches, 1.0, valid, 1.0, non_finite_gt, {100, 100}, 3.0);
    assert(undefined_projection.ground_truth_match_count == 0);
    assert(undefined_projection.homography_valid &&
           !undefined_projection.corner_error &&
           !undefined_projection.success);

    std::vector<image_search::FixedPairMetrics> pair_values;
    pair_values.insert(pair_values.end(), 23, evaluated);
    pair_values.insert(pair_values.end(), 46, invalid_homography);
    pair_values.insert(pair_values.end(), 46, empty);
    const auto aggregate = image_search::summarize_fixed_pairs(pair_values);
    assert(aggregate.pair_count == 115);
    assert(close(aggregate.valid_homography_rate, 23.0 / 115.0));
    assert(close(aggregate.success_rate, 23.0 / 115.0));
    assert(aggregate.mean_ground_truth_match_fraction &&
           close(*aggregate.mean_ground_truth_match_fraction, 0.8));
    assert(aggregate.mean_inlier_fraction &&
           close(*aggregate.mean_inlier_fraction, 0.8));
    assert(aggregate.mean_corner_error &&
           close(*aggregate.mean_corner_error, 0.0));

    const auto no_defined_fractions =
        image_search::summarize_fixed_pairs({empty});
    assert(!no_defined_fractions.mean_ground_truth_match_fraction &&
           !no_defined_fractions.mean_inlier_fraction &&
           !no_defined_fractions.mean_corner_error);

    bool rejected_bad_time = false;
    try {
        image_search::evaluate_fixed_pair(
            matches, std::numeric_limits<double>::infinity(), valid, 0.0,
            ground_truth, {100, 100}, 3.0);
    } catch (const std::invalid_argument&) {
        rejected_bad_time = true;
    }
    assert(rejected_bad_time);

    std::cout << "test_matcher_evaluation: ALL PASSED\n";
    return 0;
}
