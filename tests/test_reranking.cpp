#include "image_search/reranking.hpp"

#include <cassert>
#include <iostream>
#include <vector>

int main() {
    std::vector<image_search::CandidateResult> classic{
        {50, 4, 12, 7, 2.0, true},
        {30, 2, 12, 7, 1.0, true},
        {20, 1, 12, 9, 5.0, true},
        {10, 0, 12, 7, 1.0, true},
        {80, 6, 0, 100, -100.0, false},
        {70, 5, 0, 80, -50.0, false},
    };

    auto lightglue = classic;
    lightglue[0].ransac_inliers = 5;
    lightglue[0].median_error = 0.5;
    lightglue[1].ransac_inliers = 8;
    lightglue[1].median_error = 1.0;
    lightglue[2].ransac_inliers = 8;
    lightglue[2].median_error = 0.5;
    lightglue[3].ransac_inliers = 8;
    lightglue[3].median_error = 0.5;

    image_search::sort_candidates(classic);
    image_search::sort_candidates(lightglue);

    const std::vector<int> expected_classic{20, 10, 30, 50, 70, 80};
    for (std::size_t i = 0; i < expected_classic.size(); ++i) {
        assert(classic[i].image_id == expected_classic[i]);
    }
    const std::vector<int> expected_lightglue{10, 20, 30, 50, 70, 80};
    for (std::size_t i = 0; i < expected_lightglue.size(); ++i) {
        assert(lightglue[i].image_id == expected_lightglue[i]);
    }

    std::vector<image_search::CandidateResult> match_ranked{
        {50, 4, 0, 0, 0.0, false},
        {60, 2, 8, 0, 0.0, false},
        {70, 1, 8, 0, 0.0, false},
        {80, 3, 0, 0, 0.0, false},
    };
    image_search::sort_candidates_by_matches(match_ranked);
    assert(match_ranked[0].image_id == 70);
    assert(match_ranked[1].image_id == 60);
    assert(match_ranked[2].image_id == 80);
    assert(match_ranked[3].image_id == 50);

    std::vector<image_search::CandidateResult> empty;
    image_search::sort_candidates_by_matches(empty);
    assert(empty.empty());

    std::cout << "test_reranking: ALL PASSED\n";
    return 0;
}
