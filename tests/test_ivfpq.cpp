
#include "image_search/ivfpq.hpp"
#include "image_search/ivfflat.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

int main() {

    // 1. Test split_vectors()
    std::vector<double> v = {
        1.0, 2.0,
        3.0, 4.0,
        5.0, 6.0
    };

    int M = 3;

    auto subvectors = image_search::split_vectors(v, M);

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
        image_search::build_pq_subspaces(database, M);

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

    assert(pq_code.size() == static_cast<std::size_t>(M));

    for (std::size_t m = 0; m < pq_code.size(); ++m) {
        assert(
            pq_code[m] <
            static_cast<std::size_t>(codebooks[m].rows)
        );
    }


    // 5. Test encode_pq_database()
    auto database_codes =
        image_search::encode_pq_database(
            database,
            codebooks
        );

    assert(database_codes.size() == database.size());

    for (const auto& code : database_codes) {
        assert(code.size() == static_cast<std::size_t>(M));

        for (std::size_t m = 0; m < code.size(); ++m) {
            assert(
                code[m] <
                static_cast<std::size_t>(codebooks[m].rows)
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

    assert(std::isfinite(distance));
    assert(distance >= 0.0);


    // 7. Build IVF centers
    int kclusters = 2;

    cv::Mat ivf_centers =
        image_search::build_ivfflat_centers(
            database,
            kclusters,
            seed
        );

    assert(ivf_centers.rows == kclusters);
    assert(ivf_centers.cols == 6);


    // 8. Build inverted lists
    auto inverted_lists =
        image_search::build_inverted_lists(
            database,
            ivf_centers
        );

    assert(
        inverted_lists.size() ==
        static_cast<std::size_t>(kclusters)
    );

    // Every database vector must appear exactly once
    std::vector<int> assignment_counts(database.size(), 0);

    for (const auto& list : inverted_lists) {
        for (std::size_t index : list) {
            assert(index < database.size());
            assignment_counts[index]++;
        }
    }

    for (int count : assignment_counts) {
        assert(count == 1);
    }


    // 9. Test residual vector computation
    auto residuals =
        image_search::build_ivfpq_residuals(
            database,
            ivf_centers,
            inverted_lists
        );

    assert(residuals.size() == database.size());

    for (const auto& residual : residuals) {
        assert(residual.size() == 6);
    }

    // Two vectors and two IVF centers.
    // Each cluster has one vector, so residuals are zero.
    for (const auto& residual : residuals) {
        for (double value : residual) {
            assert(std::abs(value) < 1e-6);
        }
    }


    // 10. Test residual computation with nonzero residuals
    cv::Mat manual_centers = cv::Mat::zeros(2, 6, CV_32F);

    for (int d = 0; d < 6; ++d) {
        manual_centers.at<float>(1, d) = 5.0f;
    }

    std::vector<std::vector<std::size_t>> manual_lists = {
        {0},
        {1}
    };

    auto manual_residuals =
        image_search::build_ivfpq_residuals(
            database,
            manual_centers,
            manual_lists
        );

    // First center: (0, 0, 0, 0, 0, 0)
    assert(manual_residuals[0][0] == 1.0);
    assert(manual_residuals[0][5] == 6.0);

    // Second center: (5, 5, 5, 5, 5, 5)
    assert(manual_residuals[1][0] == 2.0);
    assert(manual_residuals[1][5] == 7.0);


    // 11. Test missing IVF assignments
    bool missing_assignment_detected = false;

    try {
        std::vector<std::vector<std::size_t>> missing_lists = {
            {0},
            {}
        };

        image_search::build_ivfpq_residuals(
            database,
            manual_centers,
            missing_lists
        );
    }
    catch (const std::invalid_argument&) {
        missing_assignment_detected = true;
    }

    assert(missing_assignment_detected);


    // 12. Train PQ codebooks using residual vectors
    auto residual_subspaces =
        image_search::build_pq_subspaces(
            residuals,
            M
        );

    assert(residual_subspaces.size() == 3);

    auto residual_codebooks =
        image_search::train_pq_codebooks(
            residual_subspaces,
            codebook_size,
            seed
        );

    assert(residual_codebooks.size() == 3);

    for (const auto& codebook : residual_codebooks) {
        assert(codebook.rows == codebook_size);
        assert(codebook.cols == 2);
    }


    // 13. Encode residual vectors
    auto residual_codes =
        image_search::encode_pq_database(
            residuals,
            residual_codebooks
        );

    assert(residual_codes.size() == database.size());

    for (const auto& code : residual_codes) {
        assert(code.size() == static_cast<std::size_t>(M));

        for (std::size_t m = 0; m < code.size(); ++m) {
            assert(
                code[m] <
                static_cast<std::size_t>(
                    residual_codebooks[m].rows
                )
            );
        }
    }


    // 14. Test residual PQ distance
    double residual_distance =
        image_search::pq_distance(
            residuals[0],
            residual_codes[0],
            residual_codebooks
        );

    assert(std::isfinite(residual_distance));
    assert(residual_distance >= 0.0);
    assert(residual_distance < 1e-6);


    // 15. Test IVFPQ search with both IVF clusters
    int nprobe = 2;
    std::size_t top_k = 2;

    auto results =
        image_search::ivfpq_search(
            database[0],
            residual_codes,
            ivf_centers,
            inverted_lists,
            residual_codebooks,
            nprobe,
            top_k
        );

    assert(results.size() == 2);

    // Query is database[0], so it should rank first.
    assert(results[0].index == 0);
    assert(results[0].distance < results[1].distance);

    for (const auto& result : results) {
        assert(result.index < database.size());
        assert(std::isfinite(result.distance));
        assert(result.distance >= 0.0);
    }

    for (std::size_t i = 1; i < results.size(); ++i) {
        assert(
            results[i - 1].distance <=
            results[i].distance
        );
    }


    // 16. Test IVFPQ search with one probed cluster
    auto results_one_cluster =
        image_search::ivfpq_search(
            database[0],
            residual_codes,
            ivf_centers,
            inverted_lists,
            residual_codebooks,
            1,
            top_k
        );

    assert(results_one_cluster.size() == 1);
    assert(results_one_cluster[0].index == 0);


    // 17. Test search with the second database vector
    auto results_second_query =
        image_search::ivfpq_search(
            database[1],
            residual_codes,
            ivf_centers,
            inverted_lists,
            residual_codebooks,
            2,
            top_k
        );

    assert(results_second_query.size() == 2);
    assert(results_second_query[0].index == 1);


    // 18. Verify squared Euclidean ADC distance
    // This test checks both pq_distance() and LUT distance.

    std::vector<cv::Mat> zero_codebooks;

    for (int m = 0; m < M; ++m) {
        zero_codebooks.push_back(
            cv::Mat::zeros(1, 2, CV_32F)
        );
    }

    std::vector<std::size_t> zero_code(
        static_cast<std::size_t>(M), 0
    );

    // Query = (1, 2, 3, 4, 5, 6)
    // Squared distance to zero:
    // 1^2 + 2^2 + 3^2 + 4^2 + 5^2 + 6^2 = 91
    double direct_pq_distance =
        image_search::pq_distance(
            v,
            zero_code,
            zero_codebooks
        );

    assert(
        std::abs(direct_pq_distance - 91.0) < 1e-6
    );


    // 19. Verify LUT produces the same squared distance
    std::vector<std::vector<std::size_t>> test_codes = {
        zero_code
    };

    std::vector<std::size_t> test_candidates = {0};

    auto lut_results =
        image_search::rank_ivfpq_candidates(
            v,
            test_codes,
            test_candidates,
            zero_codebooks,
            1
        );

    assert(lut_results.size() == 1);

    assert(
        std::abs(lut_results[0].distance - 91.0) < 1e-6
    );

    assert(
        std::abs(
            lut_results[0].distance - direct_pq_distance
        ) < 1e-6
    );


    std::cout << "test_ivfpq: ALL PASSED\n";

    return 0;
}
