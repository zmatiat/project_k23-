#include "image_search/exact_search.hpp"

#include <cassert>
#include <iostream>
#include <vector>

int main() {
    std::vector<std::vector<double>> database = {
        {0.7, 0.1, 0.1, 0.1},  // index 0
        {0.1, 0.7, 0.1, 0.1},  // index 1
        {0.1, 0.1, 0.7, 0.1}   // index 2
    };

    std::vector<double> query = {
        0.15, 0.65, 0.1, 0.1
    };

    auto results = image_search::exact_search(query, database, 2);

    assert(results.size() == 2);
    assert(results[0].index == 1);
    assert(results[1].index == 0);

    std::cout << "Exact search test passed\n";

    return 0;
}