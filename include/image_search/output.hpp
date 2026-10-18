#pragma once
#include <ostream>
#include <string>
#include <vector>

namespace image_search {

void print_output(std::ostream& out, const std::string& query_id, const std::vector<std::string>& ranked_ids, double recall5, double recall10, double ap10);

void write_summary(std::ostream& out, double mean_recall5, double mean_recall10, double map10, double average_time  );
} // namespace image_search