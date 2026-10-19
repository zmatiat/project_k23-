#include "image_search/representation.hpp"
#include "image_search/sift_extract.hpp"

#include <opencv2/core.hpp>
#include <iostream>
#include <cassert>
#include <cmath>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << " <image_path> <K>\n";
        return 1;
    }

    const std::string img_path = argv[1];
    const int K = std::stoi(argv[2]);

    std::cout << "Loading image: " << img_path << "\n";
    cv::Mat img = image_search::load_image(img_path);

    //create K centers (randomly) for testing histogram computation
    std::cout << "Creating " << K << " dummy centers...\n";
    cv::Mat centers(K, 128, CV_32F);
    cv::randu(centers, 0.0, 1.0); 

    std::cout << "Computing image vector (histogram)...\n";
    std::vector<double> vec = image_search::compute_image_vector(img, centers);

   
    //size of the vector should be K
  
    assert(vec.size() == static_cast<size_t>(K));
    std::cout << "[OK] Vector size is K (" << K << ")\n";


    //the sum of the elements in the vector should be 1.0 (normalized histogram)
  
    double sum = 0.0;
    for (double val : vec) {
        assert(val >= 0.0); // Cannot have negative values in histogram
        sum += val;
    }
    
    // Check if the sum is approximately 1.0
    if (std::abs(sum - 1.0) > 1e-5) {
        std::cerr << "FAIL: Sum is not 1.0 (it is " << sum << ")\n";
        return 1;
    }
    std::cout << "[OK] Sum of vector elements is 1.0\n";

    //Print the first 5 elements of the vector for visual inspection
    
    std::cout << "First 5 elements: ";
    for (int i = 0; i < std::min(5, K); ++i) {
        std::cout << vec[i] << " ";
    }
    std::cout << "\n";

    std::cout << "\n========================================\n";
    std::cout << "test_vectorizer: ALL PASSED\n";
    std::cout << "========================================\n";

    return 0;
}