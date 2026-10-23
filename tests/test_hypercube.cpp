#include "image_search/hypercube.hpp"
#include <iostream>
#include <cassert>
#include <random>
#include <vector>

int main() {
    const int kproj = 10; 
    const double w = 0.05;
    const int dims = 256;
    const int num_vectors = 1000;
    const unsigned int seed = 42;
    const int M = 500;
    const int probes = 10;

    std::cout << "Generating random database...\n";
    std::vector<std::vector<double>> database(num_vectors, std::vector<double>(dims));
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> dist(0.0, 1.0);

    for (int i = 0; i < num_vectors; ++i) {
        for (int j = 0; j < dims; ++j) {
            database[i][j] = dist(rng);
        }
    }

    std::cout << "Building Hypercube index...\n";
    image_search::Hypercube hc(kproj, w, dims, seed);
    hc.build(database);

    std::cout << "\n=== Test 1: Query with a database vector ===\n";
    int test_id = 42;
    auto results = hc.search(database[test_id], database, M, probes, 10);

    assert(!results.empty());
    std::cout << "Found " << results.size() << " candidates.\n";
    
    // needs to find the same vector (id 42) with a very small distance
    assert(results[0].first == test_id);
    assert(results[0].second < 1e-5); 

    std::cout << "Top-1 match ID: " << results[0].first 
              << " (Distance: " << results[0].second << ") [OK]\n";

    std::cout << "\n========================================\n";
    std::cout << "test_hypercube: ALL PASSED\n";
    std::cout << "========================================\n";

    return 0;
}