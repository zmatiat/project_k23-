#include "image_search/grouped_evaluation.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace image_search {
namespace {

void validate_metrics(const QueryRetrievalMetrics& metrics) {
    for (double value : {metrics.recall5, metrics.recall10, metrics.ap10}) {
        if (!std::isfinite(value) || value < 0.0 || value > 1.0) {
            throw std::invalid_argument("Retrieval metrics must be finite values in [0, 1]");
        }
    }
}

void add_metrics(RetrievalMetricTotals& totals, const QueryRetrievalMetrics& query) {
    totals.recall5_sum += query.recall5;
    totals.recall10_sum += query.recall10;
    totals.ap10_sum += query.ap10;
}

} // namespace

EvaluationGroupTotals& select_evaluation_group(
    GroupedEvaluationTotals& totals, std::string_view sequence_id) {
    if (sequence_id.size() > 2 && sequence_id.starts_with("i_")) {
        return totals.illumination;
    }
    if (sequence_id.size() > 2 && sequence_id.starts_with("v_")) {
        return totals.viewpoint;
    }
    throw std::invalid_argument("Unknown HPatches sequence group: " + std::string(sequence_id));
}

void accumulate_query_metrics(EvaluationGroupTotals& group,
                              const QueryEvaluationMetrics& query) {
    // Validate all fields before modifying the group, so a rejected query
    // cannot leave its counters and sums inconsistent.
    validate_metrics(query.before);
    validate_metrics(query.matches);
    validate_metrics(query.after);
    for (double time : {query.candidate_time_ms, query.matching_time_ms,
                        query.verification_time_ms}) {
        if (!std::isfinite(time) || time < 0.0) {
            throw std::invalid_argument("Query times must be finite and nonnegative");
        }
    }
    if (query.matching_time_ms > query.verification_time_ms) {
        throw std::invalid_argument("Matching time cannot exceed verification time");
    }

    ++group.query_count;
    if (query.fewer_than_C) ++group.queries_with_fewer_than_C;
    add_metrics(group.before, query.before);
    add_metrics(group.matches, query.matches);
    add_metrics(group.after, query.after);
    group.candidate_time_ms_sum += query.candidate_time_ms;
    group.matching_time_ms_sum += query.matching_time_ms;
    group.verification_time_ms_sum += query.verification_time_ms;
}

std::optional<QueryRetrievalMetrics> mean_retrieval_metrics(
    const RetrievalMetricTotals& totals, std::size_t query_count) {
    if (query_count == 0) return std::nullopt;
    const double count = static_cast<double>(query_count);
    return QueryRetrievalMetrics{totals.recall5_sum / count,
                                 totals.recall10_sum / count,
                                 totals.ap10_sum / count};
}

} // namespace image_search
