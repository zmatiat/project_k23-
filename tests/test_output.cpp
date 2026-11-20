#include "image_search/output.hpp"

#include <iostream>
#include <string>
#include <vector>
#include <sstream>
#include <cassert>

int main() {
    std::vector<std::string> ranked = {
        "v_bird/2",
        "v_bird/3",
        "v_bird/4",
        "v_bird/5",
        "v_bird/6"
    };

    image_search::print_output(
        std::cout,
        "v_bird",
        ranked,
        0.6,
        1.0,
        0.8
    );

    std::ostringstream output;
    image_search::print_retrieval_metrics(output, "Before", 0.2, 0.6, 0.3);
    image_search::print_retrieval_metrics(output, "After", 0.8, 1.0, 0.9);
    image_search::write_retrieval_summary(output, "Before", 0.2, 0.6, 0.3);
    image_search::write_retrieval_summary(output, "After", 0.8, 1.0, 0.9);
    const auto text = output.str();
    assert(text.find("Before-Recall@5: 0.2\n") != std::string::npos);
    assert(text.find("After-Recall@10: 1\n") != std::string::npos);
    assert(text.find("Before-AP@10: 0.3\n") != std::string::npos);
    assert(text.find("After-AP@10: 0.9\n") != std::string::npos);
    assert(text.find("MeanBeforeMAP@10: 0.3\n") != std::string::npos);
    assert(text.find("MeanAfterMAP@10: 0.9\n") != std::string::npos);
    std::cout << "Before/after metric output tests passed\n";
    return 0;
}
