#include "image_search/dataset.hpp"
#include "image_search/descriptor_pool.hpp"
#include "image_search/sift_extract.hpp"

#include <opencv2/core.hpp>
#include <cassert>
#include <iostream>

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: " << argv[0]
                  << " <hp_root> <split_file> <S>\n";
        return 1;
    }

    const std::string hp_root    = argv[1];
    const std::string split_file = argv[2];
    const int         S          = std::stoi(argv[3]);
    const unsigned int seed      = 1;

    std::cout << "Loading dataset...\n";
    image_search::Dataset ds(hp_root, split_file);

   
    // sample_descriptors with one image 
    
    std::cout << "\n=== Test 1: sample_descriptors ===\n";

    //take the first training sequence and the first image in it
    auto train_seqs = ds.with_type(image_search::DatasetType::Train);
    assert(!train_seqs.empty());

    const auto* first_seq = train_seqs[0];
    assert(!first_seq->images.empty());

    cv::Mat img = image_search::load_image(first_seq->images[0]);
    cv::Mat desc = image_search::extract_sift(img);

    std::cout << "First train image: "
              << first_seq->images[0].filename().string() << "\n";
    std::cout << "Total SIFT descriptors: " << desc.rows << "\n";

    assert(!desc.empty());
    assert(desc.cols == 128);  // sift descriptors are 128-dimensional

    // sample with s
    cv::Mat sampled = image_search::sample_descriptors(desc, S, seed);

    const int expected = std::min(desc.rows, S);
    std::cout << "Sampled (S=" << S << "): " << sampled.rows << " descriptors\n";

    assert(sampled.rows == expected);
    assert(sampled.cols == 128);
    assert(sampled.type() == desc.type());

  
    // same seed then same result
   
    std::cout << "\n=== Test 2: reproducibility ===\n";

    cv::Mat sampled_a = image_search::sample_descriptors(desc, S, seed);
    cv::Mat sampled_b = image_search::sample_descriptors(desc, S, seed);

    assert(sampled_a.rows == sampled_b.rows);

    // Έλεγξε ότι κάθε γραμμή είναι ίδια
    bool same = true;
    for (int i = 0; i < sampled_a.rows && same; ++i) {
        for (int j = 0; j < sampled_a.cols && same; ++j) {
            if (sampled_a.at<float>(i, j) != sampled_b.at<float>(i, j)) {
                same = false;
            }
        }
    }
    assert(same);
    std::cout << "Same seed -> same sample: OK\n";

    
    // different seed  then different result 
    
    std::cout << "\n=== Test 3: different seed ===\n";

    cv::Mat sampled_c = image_search::sample_descriptors(desc, S, seed + 1);

    bool different = false;
    if (sampled_a.rows == sampled_c.rows) {
        for (int i = 0; i < sampled_a.rows && !different; ++i) {
            for (int j = 0; j < sampled_a.cols; ++j) {
                if (sampled_a.at<float>(i, j) != sampled_c.at<float>(i, j)) {
                    different = true;
                    break;
                }
            }
        }
    }
    assert(different);
    std::cout << "Different seed -> different sample: OK\n";

    
    // collect_descriptors from all training images 
   
    std::cout << "\n=== Test 4: collect_descriptors ===\n";
    std::cout << "Collecting from all training images (may take a while)...\n";

    cv::Mat all = image_search::collect_descriptors(ds, S, seed);

    std::cout << "Total collected descriptors: " << all.rows << "\n";
    std::cout << "Columns (should be 128): "     << all.cols << "\n";

    assert(!all.empty());
    assert(all.cols == 128);

    //limit the maximum number of descriptors to 70 images * 6 sequences * S descriptors per image
    const int max_possible = 70 * 6 * S;
    std::cout << "Max possible: " << max_possible << "\n";
    assert(all.rows <= max_possible);

    
    // collect_descriptors with small s 
   
    std::cout << "\n=== Test 5: small S ===\n";

    cv::Mat all_small = image_search::collect_descriptors(ds, 5, seed);
    std::cout << "Collected with S=5: " << all_small.rows << " descriptors\n";

    assert(!all_small.empty());
    assert(all_small.cols == 128);

   
    // sample_descriptors with empty input → throw
    
    cv::Mat empty;
    bool threw = false;
    try {
        image_search::sample_descriptors(empty, S, seed);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    assert(threw);
    std::cout << "Empty input -> exception: OK\n";


    std::cout << "\n========================================\n";
    std::cout << "test_sampler: ALL PASSED\n";
    std::cout << "========================================\n";
    return 0;
}