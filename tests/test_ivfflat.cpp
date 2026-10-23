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

    // 1. Build IVFFlat centers
    cv::Mat centers =
        image_search::build_ivfflat_centers(
            database,
            kclusters,
            seed
        );

    assert(centers.rows == kclusters);
    assert(centers.cols == 3);
    assert(centers.type() == CV_32F);

    // 2. Build inverted lists
    auto inverted_lists =
        image_search::build_inverted_lists(
            database,
            centers
        );

    assert(
        inverted_lists.size() ==
        static_cast<std::size_t>(kclusters)
    );

    std::size_t total_indices = 0;

    for (const auto& list : inverted_lists) {
        total_indices += list.size();
    }

    assert(total_indices == database.size());

    // Check that every database vector appears exactly once
    std::vector<int> seen(database.size(), 0);

    for (const auto& list : inverted_lists) {
        for (std::size_t index : list) {
            assert(index < database.size());
            seen[index]++;
        }
    }

    for (int count : seen) {
        assert(count == 1);
    }

    // 3. Query and nearest clusters
    std::vector<double> query = {
        0.1, 0.2, 0.3
    };

    int nprobe = 1;

    auto nearest_clusters =
        image_search::find_nearest_clusters(
            query,
            centers,
            nprobe
        );

    assert(
        nearest_clusters.size() ==
        static_cast<std::size_t>(nprobe)
    );

    for (std::size_t cluster_id : nearest_clusters) {
        assert(
            cluster_id <
            static_cast<std::size_t>(kclusters)
        );
    }

    // 4. Collect candidates
    auto candidates =
        image_search::collect_candidates(
            nearest_clusters,
            inverted_lists
        );

    std::size_t expected_candidates = 0;

    for (std::size_t cluster_id : nearest_clusters) {
        expected_candidates +=
            inverted_lists[cluster_id].size();
    }

    assert(candidates.size() == expected_candidates);

    for (std::size_t index : candidates) {
        assert(index < database.size());
    }

    // 5. Rank candidates and keep top-k
    std::size_t top_k = 2;

    auto results =
        image_search::rank_ivfflat_candidates(
            query,
            database,
            candidates,
            top_k
        );

    assert(results.size() <= top_k);

    // Check that returned indices are valid database indices
    for (const auto& result : results) {
        assert(result.index < database.size());
    }

    // Check that results are sorted by increasing distance
    for (std::size_t i = 1; i < results.size(); ++i) {
        assert(
            results[i - 1].distance <=
            results[i].distance
        );
    }

    auto search_results = image_search::ivfflat_search(
        query,
        database,
        centers,
        inverted_lists,
        nprobe,
        top_k
    );

    assert(results.size() <= top_k);

    for (const auto& result : results) {
        assert(result.index < database.size());
    }

    for (std::size_t i = 1; i < results.size(); ++i) {
        assert(
            results[i - 1].distance <=
            results[i].distance
        );
    }

    assert(search_results.size() == results.size());

    for (std::size_t i = 0; i < results.size(); ++i) {
        assert(search_results[i].index == results[i].index);
        assert(search_results[i].distance == results[i].distance);
    }

    std::cout << "test_ivfflat: ALL PASSED\n";

    return 0;
}