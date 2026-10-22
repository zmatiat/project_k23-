#include "image_search/ivfflat.hpp"

#include <cassert>
#include <iostream>
#include <vector>

int main() {
    std::vector<std::vector<double>> database = {
        {0.1, 0.2, 0.3},
        {0.2, 0.1, 0.4},
        {0.8, 0.9, 0.7},
        {0.9, 0.8, 0.6},
        {0.4, 0.5, 0.4},
        {0.5, 0.4, 0.5}
    };

    int kclusters = 2;
    unsigned seed = 42;

    cv::Mat centers =
        image_search::build_ivfflat_centers(
            database,
            kclusters,
            seed
        );

    assert(centers.rows == kclusters);
    assert(centers.cols == 3);
    assert(centers.type() == CV_32F);

    std::cout << "test_ivfflat: ALL PASSED\n";

    return 0;
}