#include "image_search/grouped_evaluation.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <sstream>

namespace {

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void close(double actual, double expected) {
    check(std::abs(actual - expected) < 1e-12, "Unexpected grouped metric value");
}

template <typename Function>
void expect_invalid(Function operation) {
    bool rejected = false;
    try { operation(); }
    catch (const std::invalid_argument&) { rejected = true; }
    check(rejected, "Expected invalid input to be rejected");
}

} // namespace

int main() {
    try {
        using namespace image_search;
        GroupedEvaluationTotals totals;
        auto& illumination = select_evaluation_group(totals, "i_bologna");
        auto& viewpoint = select_evaluation_group(totals, "v_bird");
        check(&illumination == &totals.illumination, "Wrong illumination group");
        check(&viewpoint == &totals.viewpoint, "Wrong viewpoint group");
        for (const auto* name : {"", "i_", "v_", "x_unknown", "bird"}) {
            expect_invalid([&] { select_evaluation_group(totals, name); });
        }
        check(!mean_retrieval_metrics(illumination.before, 0), "Empty group has a mean");

        // Unequal group sizes expose accidental use of a global denominator.
        const QueryEvaluationMetrics first{
            {0.2, 0.4, 0.1}, {0.4, 0.8, 0.3}, {0.6, 1.0, 0.5}, 1, 2, 3, true};
        const QueryEvaluationMetrics second{
            {0.6, 1.0, 0.5}, {0.6, 1.0, 0.6}, {0.8, 1.0, 0.7}, 2, 4, 6, false};
        const QueryEvaluationMetrics third{
            {0.8, 1.0, 0.7}, {1.0, 1.0, 0.8}, {1.0, 1.0, 0.9}, 5, 6, 7, false};
        accumulate_query_metrics(illumination, first);
        accumulate_query_metrics(illumination, second);
        accumulate_query_metrics(viewpoint, third);
        check(illumination.query_count == 2 && viewpoint.query_count == 1, "Groups mixed queries");
        check(illumination.queries_with_fewer_than_C == 1 &&
              viewpoint.queries_with_fewer_than_C == 0, "Wrong short-list counts");
        const auto before = mean_retrieval_metrics(illumination.before, illumination.query_count);
        const auto matches = mean_retrieval_metrics(illumination.matches, illumination.query_count);
        const auto after = mean_retrieval_metrics(illumination.after, illumination.query_count);
        check(before && matches && after, "Nonempty group has no means");
        close(before->recall5, 0.4); close(before->recall10, 0.7); close(before->ap10, 0.3);
        close(matches->recall5, 0.5); close(matches->recall10, 0.9); close(matches->ap10, 0.45);
        close(after->recall5, 0.7); close(after->recall10, 1.0); close(after->ap10, 0.6);
        close(mean_retrieval_metrics(viewpoint.before, 1)->recall5, 0.8);
        close(illumination.candidate_time_ms_sum, 3);
        close(illumination.matching_time_ms_sum, 6);
        close(illumination.verification_time_ms_sum, 9);
        close((illumination.candidate_time_ms_sum + illumination.verification_time_ms_sum) / 2, 6);
        close(viewpoint.candidate_time_ms_sum, 5);

        // Homography rates use 10 illumination pairs and 5 viewpoint pairs,
        // not a fixed 115 or the combined denominator 15.
        illumination.homography.add_pair(0.0);
        illumination.homography.add_pair(6.0);
        for (int i = 0; i < 8; ++i) illumination.homography.add_pair(std::nullopt);
        for (int i = 0; i < 5; ++i) viewpoint.homography.add_pair(std::nullopt);
        check(illumination.homography.relevant_pairs() == 10 &&
              viewpoint.homography.relevant_pairs() == 5, "Homography groups mixed pairs");
        close(illumination.homography.valid_rate(), 0.2);
        close(illumination.homography.accurate_rate_5px(), 0.1);
        close(*illumination.homography.mean_corner_error(), 3.0);
        close(viewpoint.homography.valid_rate(), 0);
        check(!viewpoint.homography.mean_corner_error(), "Failures produced a mean error");

        auto invalid = first;
        invalid.after.ap10 = std::numeric_limits<double>::quiet_NaN();
        expect_invalid([&] { accumulate_query_metrics(illumination, invalid); });
        invalid = first;
        invalid.before.recall5 = 1.1;
        expect_invalid([&] { accumulate_query_metrics(illumination, invalid); });
        invalid = first;
        invalid.candidate_time_ms = -1;
        expect_invalid([&] { accumulate_query_metrics(illumination, invalid); });
        invalid = first;
        invalid.matching_time_ms = invalid.verification_time_ms + 1;
        expect_invalid([&] { accumulate_query_metrics(illumination, invalid); });
        check(illumination.query_count == 2, "Rejected query changed the count");
        close(illumination.before.recall5_sum, 0.8);
        close(illumination.candidate_time_ms_sum, 3);

        std::ostringstream report;
        write_group_summary(report, "Illumination", illumination);
        write_group_summary(report, "Viewpoint", viewpoint);
        const auto text = report.str();
        check(text.find("Illumination-QueryCount: 2\n") != std::string::npos, "Missing group count");
        check(text.find("Illumination-MeanBeforeRecall@5: 0.4\n") != std::string::npos, "Wrong output mean");
        check(text.find("Illumination-MeanMatchesMAP@10: 0.45\n") != std::string::npos, "Missing Matches mean");
        check(text.find("Illumination-AverageTotalTimeMs: 6\n") != std::string::npos, "Matching time was double counted");
        check(text.find("Illumination-HomographyPairs: 10\n") != std::string::npos, "Wrong pair denominator");
        check(text.find("Viewpoint-MeanCornerErrorPx: NA\n") != std::string::npos, "Failed estimates produced zero error");
        std::ostringstream empty_report;
        write_group_summary(empty_report, "Viewpoint", EvaluationGroupTotals{});
        const auto empty_text = empty_report.str();
        check(empty_text.find("Viewpoint-QueryCount: 0\n") != std::string::npos, "Empty group count wrong");
        check(empty_text.find("Viewpoint-MeanAfterMAP@10: NA\n") != std::string::npos, "Empty mean must be NA");
        check(empty_text.find("Viewpoint-AverageTotalTimeMs: NA\n") != std::string::npos, "Empty time must be NA");
        check(empty_text.find("Viewpoint-ValidHomographyRate: NA\n") != std::string::npos, "Empty rate must be NA");

        std::cout << "Grouped evaluation tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
}
