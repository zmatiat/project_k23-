#include "image_search/ivfpq.hpp"
#include "image_search/ivfflat.hpp"

#include <cassert>
#include <iostream>
#include <vector>

int main() {
    // 1. Test split_vectors()
    std::vector<double> v = {
        1.0, 2.0,
        3.0, 4.0,
        5.0, 6.0
    };

    int M = 3;

    auto subvectors =
        image_search::split_vectors(
            v,
            M
        );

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

    // 2. Test build_pq_subspaces()
    std::vector<std::vector<double>> database = {
        {1.0, 2.0, 3.0, 4.0, 5.0, 6.0},
        {7.0, 8.0, 9.0, 10.0, 11.0, 12.0}
    };

    auto subspaces =
        image_search::build_pq_subspaces(
            database,
            M
        );

    assert(subspaces.size() == 3);

    assert(subspaces[0].size() == 2);
    assert(subspaces[1].size() == 2);
    assert(subspaces[2].size() == 2);

    assert(subspaces[0][0][0] == 1.0);
    assert(subspaces[0][0][1] == 2.0);

    assert(subspaces[0][1][0] == 7.0);
    assert(subspaces[0][1][1] == 8.0);

    assert(subspaces[1][0][0] == 3.0);
    assert(subspaces[1][0][1] == 4.0);

    assert(subspaces[1][1][0] == 9.0);
    assert(subspaces[1][1][1] == 10.0);

    assert(subspaces[2][0][0] == 5.0);
    assert(subspaces[2][0][1] == 6.0);

    assert(subspaces[2][1][0] == 11.0);
    assert(subspaces[2][1][1] == 12.0);

    // 3. Test train_pq_codebooks()
    int codebook_size = 2;
    unsigned seed = 42;

    auto codebooks =
        image_search::train_pq_codebooks(
            subspaces,
            codebook_size,
            seed
        );

    assert(codebooks.size() == 3);

    for (const auto& codebook : codebooks) {
        assert(codebook.rows == codebook_size);
        assert(codebook.cols == 2);
        assert(codebook.type() == CV_32F);
    }

    // 4. Test encode_pq_vector()
    auto pq_code =
        image_search::encode_pq_vector(
            database[0],
            codebooks
        );

    assert(
        pq_code.size() ==
        static_cast<std::size_t>(M)
    );

    for (std::size_t m = 0; m < pq_code.size(); ++m) {
        assert(
            pq_code[m] <
            static_cast<std::size_t>(
                codebooks[m].rows
            )
        );
    }

    // 5. Test encode_pq_database()
    auto database_codes =
        image_search::encode_pq_database(
            database,
            codebooks
        );

    assert(
        database_codes.size() ==
        database.size()
    );

    for (const auto& code : database_codes) {
        assert(
            code.size() ==
            static_cast<std::size_t>(M)
        );

        for (std::size_t m = 0; m < code.size(); ++m) {
            assert(
                code[m] <
                static_cast<std::size_t>(
                    codebooks[m].rows
                )
            );
        }
    }

    // 6. Test pq_distance()
    double distance =
        image_search::pq_distance(
            database[0],
            database_codes[0],
            codebooks
        );

    assert(distance >= 0.0);

    // 7. Build IVF part
    int kclusters = 2;

    cv::Mat ivf_centers =
        image_search::build_ivfflat_centers(
            database,
            kclusters,
            seed
        );

    assert(ivf_centers.rows == kclusters);
    assert(ivf_centers.cols == 6);

    auto inverted_lists =
        image_search::build_inverted_lists(
            database,
            ivf_centers
        );

    assert(
        inverted_lists.size() ==
        static_cast<std::size_t>(kclusters)
    );

    // 8. Test IVFPQ search
    int nprobe = 1;
    std::size_t top_k = 2;

    auto results =
        image_search::ivfpq_search(
            database[0],
            database_codes,
            ivf_centers,
            inverted_lists,
            codebooks,
            nprobe,
            top_k
        );

    assert(results.size() <= top_k);

    for (const auto& result : results) {
        assert(result.index < database.size());
        assert(result.distance >= 0.0);
    }

    // Results must be sorted by increasing PQ distance
    for (std::size_t i = 1; i < results.size(); ++i) {
        assert(
            results[i - 1].distance <=
            results[i].distance
        );
    }

    std::cout << "test_ivfpq: ALL PASSED\n";

    return 0;
}