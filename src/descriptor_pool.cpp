#include "image_search/descriptor_pool.hpp"
#include "image_search/sift_extract.hpp"
#include "image_search/dataset.hpp"

#include <opencv2/core.hpp>
#include <algorithm>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace image_search {

cv::Mat sample_descriptors(const cv::Mat& descriptors, int S, unsigned int seed) {
    if (descriptors.empty()) {
        throw std::runtime_error("sample_descriptors: empty input");
    }

    const int n = descriptors.rows;
    const int take = std::min(n, S); // if n<=s take all descriptors otherwise take s 

    std::vector<int> indices(n); 
    std::iota(indices.begin(), indices.end(), 0);  

    std::mt19937 rng(seed); //generates random numbers based on the seed
    std::shuffle(indices.begin(), indices.end(), rng); //get random indices to sample from the descriptors

    cv::Mat sampled(take, descriptors.cols, descriptors.type()); 
    for (int i = 0; i < take; ++i) {
        descriptors.row(indices[i]).copyTo(sampled.row(i)); 
    }
    return sampled; 
}

cv::Mat collect_descriptors(const Dataset& dataset, int S, unsigned int seed) {
    return collect_descriptors(dataset, S, seed, [](const std::filesystem::path& path) {
        return extract_sift(load_image(path));
    });
}

cv::Mat collect_descriptors(const Dataset& dataset, int S, unsigned int seed,
    const std::function<cv::Mat(const std::filesystem::path&)>& load_descriptors) {
    cv::Mat all_descriptors;

    auto train_seqs = dataset.with_type(DatasetType::Train); //get all training sequences 

    int image_index = 0;
    for (const auto* seq : train_seqs) { 
        for (const auto& img_path : seq->images) { 
            cv::Mat descriptors = load_descriptors(img_path);
            if (descriptors.empty()) {
                ++image_index;
                continue; //skip if no descriptors were found for this image
            }
            else {
                //use image_index to ensure different seeds for each image
                cv::Mat sampled = sample_descriptors(descriptors, S, seed + static_cast<unsigned int>(image_index)); //static_cast might get removed , shouldnt be scared of overflow in this case 
                all_descriptors.push_back(sampled);
            }
            ++image_index;
        }
    }
    return all_descriptors;
}

} // namespace image_search
