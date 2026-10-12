#include "image_search/distance.hpp"

#include <iostream>
#include <vector>

using namespace std;

int main() {
    vector<double> a = {0.0, 0.0};
    vector<double> b = {3.0, 4.0};

    cout << euclidean_distance(a, b) << endl;

    return 0;
}