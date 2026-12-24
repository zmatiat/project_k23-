#include "image_search/sift_matching.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>

namespace {

using image_search::PointMatch;
using image_search::SiftFeatures;
using image_search::match_sift;

SiftFeatures make_features(int rows, float value = 0.0f) {
    SiftFeatures result;
    result.descriptors = cv::Mat(rows, 128, CV_32F, cv::Scalar(value));
    for (int row = 0; row < rows; ++row) {
        result.keypoints.emplace_back(cv::Point2f(row * 3.0f, row * 5.0f), 1.0f);
    }
    return result;
}

// Keep direct distances as an independent reference for nearest-neighbour
// selection, accepted matches and their ordering.
std::vector<PointMatch> scalar_matches(const SiftFeatures& query,
                                      const SiftFeatures& candidate, double rho) {
    std::vector<PointMatch> result;
    if (query.descriptors.empty() || candidate.descriptors.rows < 2) {
        return result;
    }
    for (int i = 0; i < query.descriptors.rows; ++i) {
        double best = std::numeric_limits<double>::infinity();
        double second = best;
        int nearest = -1;
        for (int j = 0; j < candidate.descriptors.rows; ++j) {
            double squared_distance = 0.0;
            for (int k = 0; k < 128; ++k) {
                const double difference = static_cast<double>(query.descriptors.at<float>(i, k))
                    - static_cast<double>(candidate.descriptors.at<float>(j, k));
                squared_distance += difference * difference;
            }
            if (squared_distance < best) {
                second = best;
                best = squared_distance;
                nearest = j;
            } else if (squared_distance < second) {
                second = squared_distance;
            }
        }
        if (best < rho * rho * second) {
            result.push_back({
                query.keypoints[i].pt,
                candidate.keypoints[nearest].pt,
                static_cast<std::size_t>(i),
                static_cast<std::size_t>(nearest)
            });
        }
    }
    return result;
}

void check_against_scalar(const SiftFeatures& query, const SiftFeatures& candidate,
                          double rho) {
    const auto expected = scalar_matches(query, candidate, rho);
    const auto actual = match_sift(query, candidate, rho);
    assert(actual.size() == expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        assert(actual[i].query == expected[i].query);
        assert(actual[i].candidate == expected[i].candidate);
        assert(actual[i].query_index == expected[i].query_index);
        assert(actual[i].candidate_index == expected[i].candidate_index);
    }
}

template <typename Function>
void expect_invalid_argument(Function operation) {
    bool threw = false;
    try {
        operation();
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    assert(threw);
}

void check_basic_matching() {
    auto query = make_features(1);
    query.keypoints[0].pt = cv::Point2f(10, 20);
    auto candidate = make_features(2);
    candidate.keypoints[0].pt = cv::Point2f(30, 40);
    candidate.keypoints[1].pt = cv::Point2f(50, 60);

    // Distances are 1 and 4, so the first candidate passes the ratio test.
    candidate.descriptors.at<float>(0, 0) = 1.0f;
    candidate.descriptors.at<float>(1, 0) = 4.0f;
    const auto matches = match_sift(query, candidate, 0.8);
    assert(matches.size() == 1);
    assert(matches[0].query == cv::Point2d(10, 20));
    assert(matches[0].candidate == cv::Point2d(30, 40));
    assert(matches[0].query_index == 0);
    assert(matches[0].candidate_index == 0);

    // Equal distances and identical descriptors are both ambiguous.
    candidate.descriptors.at<float>(1, 0) = 1.0f;
    assert(match_sift(query, candidate, 0.8).empty());
    candidate.descriptors.setTo(0.0f);
    assert(match_sift(query, candidate, 0.8).empty());

    // Distances 1 and 2 lie exactly on the strict rho=0.5 threshold.
    candidate.descriptors.at<float>(0, 0) = 1.0f;
    candidate.descriptors.at<float>(1, 0) = 2.0f;
    assert(match_sift(query, candidate, 0.5).empty());
    candidate.descriptors.at<float>(1, 0) = std::nextafter(2.0f, 3.0f);
    assert(match_sift(query, candidate, 0.5).size() == 1);
    candidate.descriptors.at<float>(1, 0) = std::nextafter(2.0f, 1.0f);
    assert(match_sift(query, candidate, 0.5).empty());

    SiftFeatures empty;
    assert(match_sift(empty, candidate).empty());
    assert(match_sift(query, empty).empty());
    auto single = make_features(1);
    assert(match_sift(query, single).empty());
}

void check_blocks_and_strided_storage() {
    std::mt19937 random(42);
    std::uniform_int_distribution<int> integer(0, 255);
    auto query = make_features(67);
    auto candidate = make_features(521);

    // Rows have padding: treating the cv::Mat as one contiguous array is wrong.
    cv::Mat query_storage(67, 132, CV_32F);
    cv::Mat candidate_storage(521, 132, CV_32F);
    query.descriptors = query_storage(cv::Rect(2, 0, 128, 67));
    candidate.descriptors = candidate_storage(cv::Rect(2, 0, 128, 521));
    assert(!query.descriptors.isContinuous());
    assert(!candidate.descriptors.isContinuous());
    for (auto* features : {&query, &candidate}) {
        for (int i = 0; i < features->descriptors.rows; ++i) {
            for (int k = 0; k < 128; ++k) {
                features->descriptors.at<float>(i, k) = static_cast<float>(integer(random));
            }
        }
    }
    // Include accepted matches in both query blocks and the final candidate block.
    for (int i = 0; i < query.descriptors.rows; ++i) {
        const int j = i == 66 ? 520 : (i * 11) % 521;
        query.descriptors.row(i).copyTo(candidate.descriptors.row(j));
        candidate.descriptors.at<float>(j, 0) += 0.25f;
    }
    for (double rho : {0.5, 0.8, 0.95}) {
        check_against_scalar(query, candidate, rho);
    }
    assert(match_sift(query, candidate).size() == 67);

    // A tied nearest neighbour in another candidate block must reject the match.
    auto tied_query = make_features(1);
    auto tied_candidate = make_features(521, 100.0f);
    tied_candidate.descriptors.row(3).setTo(0.0f);
    tied_candidate.descriptors.row(512).setTo(0.0f);
    check_against_scalar(tied_query, tied_candidate, 0.8);
    assert(match_sift(tied_query, tied_candidate).empty());
}

void check_roundoff_sensitive_distances() {
    // The norm/dot-product identity subtracts very large, nearly equal values.
    // Direct squared distances are only 64 and 256 despite the large offset.
    auto query = make_features(1, 1.0e8f);
    auto candidate = make_features(2, 1.0e8f);
    candidate.descriptors.at<float>(0, 0) += 8.0f;
    candidate.descriptors.at<float>(1, 0) += 16.0f;
    check_against_scalar(query, candidate, 0.8);
    check_against_scalar(query, candidate, 0.5);
    assert(match_sift(query, candidate, 0.8).size() == 1);
    assert(match_sift(query, candidate, 0.5).empty());

    // Fractional, signed descriptors exercise rounding beyond integer SIFT data.
    std::mt19937 random(73);
    std::uniform_real_distribution<float> fractional(-20.0f, 20.0f);
    query = make_features(65);
    candidate = make_features(517);
    for (auto* features : {&query, &candidate}) {
        for (int i = 0; i < features->descriptors.rows; ++i) {
            for (int k = 0; k < 128; ++k) {
                features->descriptors.at<float>(i, k) = fractional(random);
            }
        }
    }
    // Put almost coincident neighbours around queries in different blocks.
    for (int i = 0; i < 5; ++i) {
        query.descriptors.row(i).copyTo(candidate.descriptors.row(i));
        query.descriptors.row(i).copyTo(candidate.descriptors.row(512 + i));
        candidate.descriptors.at<float>(i, 0) += 0.125f;
        candidate.descriptors.at<float>(512 + i, 0) += 0.25f;
    }
    for (double rho : {0.5, 0.8, 0.95}) {
        check_against_scalar(query, candidate, rho);
    }
}

void check_invalid_inputs() {
    const auto query = make_features(1);
    const auto candidate = make_features(2);
    for (double rho : {0.0, 1.0, -0.1, std::numeric_limits<double>::infinity(),
                       std::numeric_limits<double>::quiet_NaN()}) {
        expect_invalid_argument([&] { match_sift(query, candidate, rho); });
    }
    auto malformed = make_features(1);
    malformed.keypoints.clear();
    expect_invalid_argument([&] { match_sift(malformed, candidate); });
    malformed = make_features(1);
    malformed.descriptors = cv::Mat::zeros(1, 127, CV_32F);
    expect_invalid_argument([&] { match_sift(query, malformed); });
    malformed.descriptors = cv::Mat::zeros(1, 128, CV_64F);
    expect_invalid_argument([&] { match_sift(malformed, candidate); });
    const int sizes[] = {1, 2, 128};
    malformed.descriptors = cv::Mat(3, sizes, CV_32F, cv::Scalar(0));
    expect_invalid_argument([&] { match_sift(malformed, candidate); });
    for (float invalid : {std::numeric_limits<float>::infinity(),
                           std::numeric_limits<float>::quiet_NaN()}) {
        malformed = make_features(1);
        malformed.descriptors.at<float>(0, 17) = invalid;
        expect_invalid_argument([&] { match_sift(malformed, candidate); });
        malformed = make_features(1);
        malformed.keypoints[0].pt.x = invalid;
        expect_invalid_argument([&] { match_sift(query, malformed); });
    }
}

} // namespace

int main() {
    check_basic_matching();
    check_blocks_and_strided_storage();
    check_roundoff_sensitive_distances();
    check_invalid_inputs();
    std::cout << "Matching tests passed\n";
}
