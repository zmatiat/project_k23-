#include "image_search/kmeans.hpp"
#include "image_search/dataset.hpp"
#include "image_search/descriptor_pool.hpp"
#include "image_search/sift_extract.hpp"

#include <opencv2/core.hpp>
#include <iostream>
#include <cassert>

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: " << argv[0] << " <hp_root> <split_file> <K>\n";
        return 1;
    }

    const std::string hp_root    = argv[1];
    const std::string split_file = argv[2];
    const int K = std::stoi(argv[3]);
    const unsigned int seed = 42;

    std::cout << "Loading dataset...\n";
    image_search::Dataset ds(hp_root, split_file);

    // Collect descriptors from the first two training sequences
    auto train_seqs = ds.with_type(image_search::DatasetType::Train);
    assert(!train_seqs.empty());

    cv::Mat all_desc;
    int seqs_to_use = std::min(2, (int)train_seqs.size());
    
    std::cout << "Extracting SIFT descriptors from " << seqs_to_use << " sequences...\n";
    for (int i = 0; i < seqs_to_use; ++i) {
        for (const auto& img_path : train_seqs[i]->images) {
            cv::Mat img = image_search::load_image(img_path);
            cv::Mat desc = image_search::extract_sift(img);
            if (!desc.empty()) {
                all_desc.push_back(desc);
            }
        }
    }

    std::cout << "Total descriptors collected: " << all_desc.rows << "\n";

    std::cout << "Running K-Means with K=" << K << "...\n";
    
    // Run K-Means and get the cluster centers
    cv::Mat centers1 = image_search::train_kmeans(all_desc, K, seed, 50);
    
    
    assert(centers1.rows == K);
    assert(centers1.cols == 128);
    assert(centers1.type() == CV_32F);
    std::cout << "Centers shape: " << centers1.rows << " x " << centers1.cols << " [OK]\n";

    // Second run with the same seed to check reproducibility
    std::cout << "Running K-Means again with same seed...\n";
    cv::Mat centers2 = image_search::train_kmeans(all_desc, K, seed, 50);

    bool identical = true;
    for (int i = 0; i < K && identical; ++i) {
        for (int j = 0; j < 128 && identical; ++j) {
            if (centers1.at<float>(i, j) != centers2.at<float>(i, j)) {
                identical = false;
            }
        }
    }
    assert(identical);
    std::cout << "Reproducibility test [OK]\n";

    std::cout << "\n========================================\n";
    std::cout << "test_kmeans: ALL PASSED\n";
    std::cout << "========================================\n";

    return 0;
}