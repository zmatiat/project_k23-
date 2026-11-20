#include "image_search/homography_evaluation.hpp"

#include <cassert>
#include <cmath>
#include <iostream>

int main() {
    cv::Matx33d identity = cv::Matx33d::eye();
    bool finite = false;
    const double identity_error =
        image_search::project_corner_error(
            identity, identity, 640, 480, finite);
    assert(finite);
    assert(std::abs(identity_error) < 1e-12);

    cv::Matx33d offset(
        1, 0, 10,
        0, 1, 0,
        0, 0, 1);
    const double offset_error =
        image_search::project_corner_error(
            offset, identity, 640, 480, finite);
    assert(finite);
    assert(std::abs(offset_error - 10.0) < 1e-12);
    std::cout << "test_homography_evaluation: ALL PASSED\n";
    return 0;
}
