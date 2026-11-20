#include "image_search/output.hpp"

namespace image_search {

void print_output(std::ostream& out, const std::string& query_id, const std::vector<std::string>& ranked_ids, double recall5, double recall10, double ap10) {
    out << "Query: " << query_id << "\n";
    for (std::size_t i = 0; i < ranked_ids.size() && i < 10; ++i) {
        out << "Rank-" << i + 1 << ": " << ranked_ids[i] << "\n";
    }
    out << "Recall@5: " << recall5 << "\n";
    out << "Recall@10: " << recall10 << "\n";
    out << "AP@10: " << ap10 << "\n";
}

void write_summary(std::ostream& out, double mean_recall5, double mean_recall10, double map10, double average_time) {
    out << "Mean Recall@5: " << mean_recall5 << "\n";
    out << "Mean Recall@10: " << mean_recall10 << "\n";
    out << "mAP@10: " << map10 << "\n";
    out << "Average query time: " << average_time << "\n";
}

void print_retrieval_metrics(std::ostream& out, const std::string& stage, double recall5, double recall10, double ap10) {
    out << stage << "-Recall@5: " << recall5 << '\n'
        << stage << "-Recall@10: " << recall10 << '\n'
        << stage << "-AP@10: " << ap10 << '\n';
}

void write_retrieval_summary(std::ostream& out, const std::string& stage, double mean_recall5, double mean_recall10, double map10) {
    out << "Mean" << stage << "Recall@5: " << mean_recall5 << '\n'
        << "Mean" << stage << "Recall@10: " << mean_recall10 << '\n'
        << "Mean" << stage << "MAP@10: " << map10 << '\n';
}

void write_homography_summary(std::ostream& out, std::size_t relevant_pairs,
                             double valid_rate, double accurate_rate_5px,
                             std::optional<double> mean_corner_error) {
    out << "HomographyPairs: " << relevant_pairs << '\n'
        << "ValidHomographyRate: " << valid_rate << '\n'
        << "AccurateHomographyRate5px: " << accurate_rate_5px << '\n'
        << "MeanCornerErrorPx: ";
    if (mean_corner_error) out << *mean_corner_error;
    else out << "NA";
    out << '\n';
}

}
