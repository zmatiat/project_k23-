#include "image_search/ranking.hpp"

#include <iostream>
#include <vector>

using namespace std;

int main() {
    vector<double> query = {0.0, 0.0};

    vector<vector<double>> database = {
        {3.0, 4.0},   // index 0 -> distance 5
        {1.0, 0.0},   // index 1 -> distance 1
        {0.0, 2.0},   // index 2 -> distance 2
        {0.0, 0.0},   // index 3 -> distance 0
        {-3.0, -4.0}  // index 4 -> distance 5
    };

    vector<image_search::RankedResult> results =
        image_search::rank_by_distance(query, database, 3);

    for (const auto& result : results) {
        cout << "index: " << result.index
             << ", distance: " << result.distance
             << endl;
    }

    return 0;
}