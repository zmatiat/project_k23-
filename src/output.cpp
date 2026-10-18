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
    out << "Average query time: " << average_time << " \n";
}

}