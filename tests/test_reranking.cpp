#include "image_search/reranking.hpp"

#include <cassert>
#include <iostream>
#include <vector>

int main() {
    std::vector<image_search::CandidateResult> candidates{
        {30, 0, 12, 5, 1.8, true},
        {10, 1, 20, 9, 2.2, true},
        {20, 2, 8, 5, 1.2, true},
        {40, 3, 2, 0, 100.0, false},
    };

    image_search::sort_candidates(candidates);

    assert(candidates[0].image_id == 10);
    assert(candidates[1].image_id == 20);
    assert(candidates[2].image_id == 30);
    assert(candidates[3].image_id == 40);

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
