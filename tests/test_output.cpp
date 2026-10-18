#include "image_search/output.hpp"

#include <iostream>
#include <string>
#include <vector>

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

    return 0;
}