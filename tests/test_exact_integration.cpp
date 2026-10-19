#include "image_search/dataset.hpp"
#include "image_search/sift_extract.hpp"
#include "image_search/kmeans.hpp"
#include "image_search/representation.hpp"
#include "image_search/exact_search.hpp"

#include <cassert>
#include <iostream>
#include <vector>
#include <algorithm>

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr
            << "Usage: " << argv[0]
            << " <hp_root> <split_file> <K>\n";
        return 1;
    }

    const std::string hp_root = argv[1];
    const std::string split_file = argv[2];
    const int K = std::stoi(argv[3]);

    const unsigned int seed = 42;

    // Load dataset
    image_search::Dataset ds(hp_root, split_file);

    auto train_seqs =
        ds.with_type(image_search::DatasetType::Train);

    auto validation_seqs =
        ds.with_type(image_search::DatasetType::Validation);

    assert(!train_seqs.empty());
    assert(!validation_seqs.empty());

    // 1. Create real K-means centers from training images    

    cv::Mat all_descriptors;

    // Only a few training sequences are enough for this integration test.
    int sequences_to_use =
        std::min(2, static_cast<int>(train_seqs.size()));

    for (int i = 0; i < sequences_to_use; ++i) {
        for (const auto& image_path : train_seqs[i]->images) {

            cv::Mat image =
                image_search::load_image(image_path);

            cv::Mat descriptors =
                image_search::extract_sift(image);

            if (!descriptors.empty()) {
                all_descriptors.push_back(descriptors);
            }
        }
    }

    assert(!all_descriptors.empty());

    cv::Mat centers =
        image_search::train_kmeans(
            all_descriptors,
            K,
            seed,
            50
        );

    assert(centers.rows == K);

    // 2. Use a real validation sequence
    //    I1 = query
    //    I2...I6 = database

    const auto* sequence = validation_seqs.front();

    assert(sequence->images.size() >= 6);

    cv::Mat query_image =
        image_search::load_image(sequence->images[0]);

    std::vector<double> query_vector =
        image_search::compute_image_vector(
            query_image,
            centers
        );

    assert(query_vector.size() ==
           static_cast<std::size_t>(K));


    // 3. Convert real database images to vectors

    std::vector<std::vector<double>> database_vectors;

    for (std::size_t i = 1; i < 6; ++i) {

        cv::Mat image =
            image_search::load_image(sequence->images[i]);

        std::vector<double> image_vector =
            image_search::compute_image_vector(
                image,
                centers
            );

        assert(image_vector.size() ==
               static_cast<std::size_t>(K));

        database_vectors.push_back(image_vector);
    }

    // 4. Run Exact Search

    auto results =
        image_search::exact_search(
            query_vector,
            database_vectors,
            5
        );

    assert(results.size() == 5);

    // Every returned index must correspond to a DB image
    for (const auto& result : results) {
        assert(result.index < database_vectors.size());
    }

    // Distances must be sorted from nearest to farthest
    for (std::size_t i = 1; i < results.size(); ++i) {
        assert(
            results[i - 1].distance <=
            results[i].distance
        );
    }

    // Print result for inspection
    std::cout << "Exact Search ranking:\n";

    for (std::size_t rank = 0; rank < results.size(); ++rank) {
        std::cout
            << "Rank-" << rank + 1
            << ": database index "
            << results[rank].index
            << ", distance = "
            << results[rank].distance
            << '\n';
    }

    std::cout
        << "\ntest_exact_integration: ALL PASSED\n";

    return 0;
}