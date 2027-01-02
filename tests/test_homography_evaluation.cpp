#include "image_search/homography_evaluation.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <filesystem>
#include <fstream>
#include <cstdlib>
#include <stdexcept>

namespace {
struct TemporaryDirectory {
    std::filesystem::path path;
    TemporaryDirectory() {
        std::string pattern = (std::filesystem::temp_directory_path() /
                               "k23_gt_test_XXXXXX").string();
        const char* created = ::mkdtemp(pattern.data());
        if (!created) throw std::runtime_error("Cannot create test directory");
        path = created;
    }
    ~TemporaryDirectory() {
        std::error_code ignored;
        std::filesystem::remove_all(path, ignored);
    }
};
}

int main() {
    cv::Matx33d identity = cv::Matx33d::eye();
    bool finite = false;
    const double identity_error =
        image_search::project_corner_error(
            identity, identity, 640, 480, finite);
    assert(finite);
    assert(std::abs(identity_error) < 1e-12);

    cv::Matx33d scaled_identity = 12.0 * identity;
    const double scaled_identity_error =
        image_search::project_corner_error(
            scaled_identity, identity, 640, 480, finite);
    assert(finite);
    assert(std::abs(scaled_identity_error) < 1e-12);

    cv::Matx33d offset(
        1, 0, 10,
        0, 1, 0,
        0, 0, 1);
    const double offset_error =
        image_search::project_corner_error(
            offset, identity, 640, 480, finite);
    assert(finite);
    assert(std::abs(offset_error - 10.0) < 1e-12);

    const double zero_width_error =
        image_search::project_corner_error(
            identity, identity, 0, 480, finite);
    assert(!finite);
    assert(!std::isfinite(zero_width_error));

    using image_search::evaluate_homography;
    const auto close = [](double a, double b) { return std::abs(a - b) < 1e-12; };
    for (double scale : {1e-15, 1.0, 1e15}) {
        const auto error = evaluate_homography(identity * scale, 4, identity, {640, 480});
        assert(error && close(*error, 0.0));
    }
    assert(!evaluate_homography(identity, 3, identity, {640, 480}));
    assert(!evaluate_homography(identity, 4, identity, {0, 480}));
    assert(!evaluate_homography(cv::Matx33d::zeros(), 4, identity, {640, 480}));
    const cv::Matx33d ill_conditioned(1, 0, 0, 0, 1, 0, 0, 0, 1e-15);
    assert(!evaluate_homography(ill_conditioned, 4, identity, {640, 480}));
    auto non_finite = identity;
    non_finite(0, 0) = std::numeric_limits<double>::quiet_NaN();
    assert(!evaluate_homography(non_finite, 4, identity, {640, 480}));
    // Invertible matrix, but the origin corner projects to infinity.
    const cv::Matx33d horizon(1, 0, 1, 0, 1, 0, 1, 0, 0);
    assert(!evaluate_homography(horizon, 4, identity, {640, 480}));

    // Two valid pairs and 113 failures: denominator stays 115, not two.
    // Exactly 5px is valid but not accurate (strict threshold).
    image_search::HomographyMetrics metrics;
    metrics.add_pair(0.0);
    metrics.add_pair(5.0);
    for (int i = 0; i < 113; ++i) metrics.add_pair(std::nullopt);
    assert(metrics.relevant_pairs() == 115);
    assert(metrics.valid_pairs() == 2 && metrics.accurate_pairs_5px() == 1);
    assert(close(metrics.valid_rate(), 2.0 / 115));
    assert(close(metrics.accurate_rate_5px(), 1.0 / 115));
    assert(metrics.mean_corner_error() && close(*metrics.mean_corner_error(), 2.5));

    image_search::HomographyMetrics undefined_corner;
    undefined_corner.add_pair(true, std::nullopt);
    undefined_corner.add_pair(true, 5.0);
    undefined_corner.add_pair(false, std::nullopt);
    assert(undefined_corner.relevant_pairs() == 3);
    assert(undefined_corner.valid_pairs() == 2);
    assert(undefined_corner.accurate_pairs_5px() == 0);
    assert(close(undefined_corner.valid_rate(), 2.0 / 3.0));
    assert(close(undefined_corner.accurate_rate_5px(), 0.0));
    assert(undefined_corner.mean_corner_error() &&
           close(*undefined_corner.mean_corner_error(), 5.0));

    image_search::HomographyMetrics failures;
    assert(failures.valid_rate() == 0 && !failures.mean_corner_error());
    for (int i = 0; i < 5; ++i) failures.add_pair(std::nullopt);
    assert(failures.relevant_pairs() == 5 && failures.valid_rate() == 0);
    assert(failures.accurate_rate_5px() == 0 && !failures.mean_corner_error());
    bool rejected = false;
    try { failures.add_pair(std::numeric_limits<double>::infinity()); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected && failures.relevant_pairs() == 5);

    TemporaryDirectory directory;
    const auto filename = (directory.path / "H_1_2").string();
    assert(!image_search::read_ground_truth_homography(filename.c_str()));
    std::ofstream(filename) << "1 0 0\n0 1 0\n0 0 1\n";
    assert(image_search::read_ground_truth_homography(filename.c_str()));
    std::ofstream(filename) << "1 0 0\n0 1\n";
    assert(!image_search::read_ground_truth_homography(filename.c_str()));
    std::ofstream(filename) << "1 0 0\n0 1 0\n0 0 0\n";
    assert(!image_search::read_ground_truth_homography(filename.c_str()));

    std::cout << "test_homography_evaluation: ALL PASSED\n";
    return 0;
}
