#include "image_search/reranking.hpp"

#include <algorithm>
#include <limits>

namespace image_search {

void sort_candidates(std::vector<CandidateResult>& candidates) {
    //Preserve retrieval rank only as the final tie-breaker.
    std::stable_sort(candidates.begin(), candidates.end(),
        [](const CandidateResult& a, const CandidateResult& b) {
            //Invalid homographies sort as zero inlier candidates.
            const int a_inliers = a.is_valid ? a.ransac_inliers : 0;
            const int b_inliers = b.is_valid ? b.ransac_inliers : 0;
            if (a_inliers != b_inliers) {
                return a_inliers > b_inliers;
            }

            //invalid candidates have no meaningful median error.
            const double a_median = a.is_valid ? a.median_error
                                                : std::numeric_limits<double>::max();
            const double b_median = b.is_valid ? b.median_error
                                                : std::numeric_limits<double>::max();
            if (a_median != b_median) {
                return a_median < b_median;
            }
            return a.initial_rank < b.initial_rank;
        });
}

} // namespace image_search
