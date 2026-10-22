#include "image_search/lsh.hpp"
#include <iostream>
#include <cassert>
#include <random>
#include <vector>

int main() {
    // parameters 
    const int k = 4;            // default LSH k
    const int L = 5;            // default LSH L
    const double w = 0.05;      // default LSH w
    const int dims = 256;       // K dimensions for the vectors
    const int num_vectors = 1000; //size of database 
    const unsigned int seed = 42;

    std::cout << "Generating random database (" << num_vectors << " vectors of dim " << dims << ")...\n";
    std::vector<std::vector<double>> database(num_vectors, std::vector<double>(dims));
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> dist(0.0, 1.0);

    for (int i = 0; i < num_vectors; ++i) {
        for (int j = 0; j < dims; ++j) {
            database[i][j] = dist(rng);
        }
    }

    std::cout << "Building LSH index...\n";
    image_search::LSH lsh(k, L, w, dims, num_vectors, seed);
    lsh.build(database);

    
    // search for a vector that is in the database
 
    std::cout << "\n=== Test 1: Query with a database vector ===\n";
    int test_id = 42;
    auto results = lsh.search(database[test_id], database, 10);

    assert(!results.empty());
    std::cout << "Found " << results.size() << " candidates.\n";
    
    // top 1 result should be the same vector (id 42) with a very small distance
    assert(results[0].first == test_id);
    assert(results[0].second < 1e-5); // distance should be very small (close to 0)

    std::cout << "Top-1 match ID: " << results[0].first 
              << " (Distance: " << results[0].second << ") [OK]\n";

    //search with random query vector (not in the database)
    std::cout << "\n=== Test 2: Query with a random vector ===\n";
    std::vector<double> random_query(dims);
    for (int j = 0; j < dims; ++j) {
        random_query[j] = dist(rng);
    }

    auto random_results = lsh.search(random_query, database, 10);
    std::cout << "Found " << random_results.size() << " candidates for random query.\n";
    
    std::cout << "\n========================================\n";
    std::cout << "test_lsh: ALL PASSED\n";
    std::cout << "========================================\n";

    return 0;
}