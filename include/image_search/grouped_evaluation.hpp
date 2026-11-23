#pragma once

#include "image_search/homography_evaluation.hpp"
#include <cstddef>

namespace image_search {

// Sums across queries. Divide by the group's query_count to obtain means.
struct RetrievalMetricTotals {
    double recall5_sum = 0.0;
    double recall10_sum = 0.0;
    double ap10_sum = 0.0;
};

// Statistics for one sequence category. Each group keeps its own denominator;
// its homography rates use five relevant pairs per query in that group.
struct EvaluationGroupTotals {
    std::size_t query_count = 0;
    std::size_t queries_with_fewer_than_C = 0;

    RetrievalMetricTotals before;
    RetrievalMetricTotals matches;
    RetrievalMetricTotals after;

    double candidate_time_ms_sum = 0.0;
    double matching_time_ms_sum = 0.0;
    double verification_time_ms_sum = 0.0;
    // Total query time is candidate + verification; matching is included
    // in verification and must not be added again.

    HomographyMetrics homography;
};

struct GroupedEvaluationTotals {
    EvaluationGroupTotals illumination; // Sequence names starting with i_.
    EvaluationGroupTotals viewpoint;    // Sequence names starting with v_.
};

} // namespace image_search
