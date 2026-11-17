#include "image_search/sift_matching.hpp"
#include <cassert>
#include <iostream>

int main() {
    using namespace image_search;

    SiftFeatures query;
    query.descriptors = cv::Mat::zeros(1, 128, CV_32F);
    query.keypoints.emplace_back(cv::Point2f(10, 20), 1.0f);

    SiftFeatures candidate;
    candidate.descriptors = cv::Mat::zeros(2, 128, CV_32F);
    candidate.keypoints.emplace_back(cv::Point2f(30, 40), 1.0f);
    candidate.keypoints.emplace_back(cv::Point2f(50, 60), 1.0f);

    // Only the first component differs: distances are 1 and 4.
    candidate.descriptors.at<float>(0, 0) = 1.0f;
    candidate.descriptors.at<float>(1, 0) = 4.0f;

    auto matches = match_sift(query, candidate, 0.8);

    // 1 < 0.8 * 4, so the nearest descriptor must be accepted.
    assert(matches.size() == 1);
    assert(matches[0].query == cv::Point2d(10, 20));
    assert(matches[0].candidate == cv::Point2d(30, 40));

    // Equal distances are ambiguous and must be rejected.
    candidate.descriptors.at<float>(1, 0) = 1.0f;
    assert(match_sift(query, candidate, 0.8).empty());

    std::cout << "Matching tests passed\n";

    // No query descriptors: no matches.
    SiftFeatures empty;
    assert(match_sift(empty, candidate).empty());

    // No candidate descriptors: no matches.
    assert(match_sift(query, empty).empty());

    // Exactly at the ratio threshold: reject.
    // Distances are 1 and 2; with rho = 0.5:
    // 1 < 0.5 * 2 is false.
    candidate.descriptors.at<float>(0, 0) = 1.0f;
    candidate.descriptors.at<float>(1, 0) = 2.0f;
    assert(match_sift(query, candidate, 0.5).empty());

    // Only one candidate descriptor: cannot apply the ratio test.
    SiftFeatures single;
    single.descriptors = candidate.descriptors.row(0).clone();
    single.keypoints.push_back(candidate.keypoints[0]);

    assert(match_sift(query, single).empty());
}