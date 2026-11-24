#pragma once

#include "image_search/homography_evaluation.hpp"
#include <cstddef>
#include <optional>
#include <string_view>
#include <ostream>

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

// Values for one query, before they are added to any totals.
struct QueryRetrievalMetrics {
    double recall5 = 0.0;
    double recall10 = 0.0;
    double ap10 = 0.0;
};

struct QueryEvaluationMetrics {
    QueryRetrievalMetrics before;
    QueryRetrievalMetrics matches;
    QueryRetrievalMetrics after;
    double candidate_time_ms = 0.0;
    double matching_time_ms = 0.0;
    double verification_time_ms = 0.0;
    bool fewer_than_C = false;
};

// Returns a reference to the selected group. Unknown/empty sequence IDs throw
// std::invalid_argument instead of silently entering the wrong category.
EvaluationGroupTotals& select_evaluation_group(
    GroupedEvaluationTotals& totals, std::string_view sequence_id);

// Add exactly one query's retrieval metrics and timings. Invalid values throw
// std::invalid_argument before changing totals. Record its five homography
// outcomes separately using group.homography.add_pair(error_or_nullopt).
void accumulate_query_metrics(EvaluationGroupTotals& group,
                              const QueryEvaluationMetrics& query);

// Empty groups have no mean, allowing the output stage to report NA.
std::optional<QueryRetrievalMetrics> mean_retrieval_metrics(
    const RetrievalMetricTotals& totals, std::size_t query_count);

// Prefix every field with the group name so global output fields are preserved.
// Undefined means/rates for empty groups are written as NA.
void write_group_summary(std::ostream& out, std::string_view group_name,
                         const EvaluationGroupTotals& group);

} // namespace image_search
