#include "image_search/sift_extract.hpp"
#include <iostream>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <image_path>\n";
        return 1;
    }

    auto img = image_search::load_image(argv[1]);
    std::cout << "Image loaded: " << img.cols << "x" << img.rows << "\n";

    auto desc = image_search::extract_sift(img);
    std::cout << "Descriptors: " << desc.rows << " x " << desc.cols << "\n";

    if (desc.empty()) {
        std::cerr << "FAIL: no descriptors found\n";
        return 1;
    }

    std::cout << "test_sift: ALL PASSED\n";
    return 0;
}