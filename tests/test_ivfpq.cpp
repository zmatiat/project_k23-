#include "image_search/ivfpq.hpp"

#include <cassert>
#include <iostream>
#include <vector>

int main() {
    std::vector<double> v = {
        1.0, 2.0,
        3.0, 4.0,
        5.0, 6.0
    };

    int M = 3;

    auto subvectors =
        image_search::split_vectors(v, M);

    assert(subvectors.size() == 3);

    assert(subvectors[0].size() == 2);
    assert(subvectors[1].size() == 2);
    assert(subvectors[2].size() == 2);

    assert(subvectors[0][0] == 1.0);
    assert(subvectors[0][1] == 2.0);

    assert(subvectors[1][0] == 3.0);
    assert(subvectors[1][1] == 4.0);

    assert(subvectors[2][0] == 5.0);
    assert(subvectors[2][1] == 6.0);

    std::cout << "test_ivfpq: ALL PASSED\n";

    return 0;
}