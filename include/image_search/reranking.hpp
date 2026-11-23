#pragma once

#include <vector>

namespace image_search {

struct CandidateResult {
    int image_id;
    int initial_rank;
    int sift_matches;
    int ransac_inliers;
    double median_error;
    bool is_valid;
};

void sort_candidates(std::vector<CandidateResult>& candidates);
void sort_candidates_by_matches(std::vector<CandidateResult>& candidates);

} // namespace image_search
