#pragma once
#include <ostream>
#include <string>
#include <vector>

namespace image_search {

void print_output(std::ostream& out, const std::string& query_id, const std::vector<std::string>& ranked_ids, double recall5, double recall10, double ap10);

void write_summary(std::ostream& out, double mean_recall5, double mean_recall10, double map10, double average_time  );

// stage is "Before" or "After" for the assignment 2 output fields.
void print_retrieval_metrics(std::ostream& out, const std::string& stage, double recall5, double recall10, double ap10);
void write_retrieval_summary(std::ostream& out, const std::string& stage, double mean_recall5, double mean_recall10, double map10);
} // namespace image_search
