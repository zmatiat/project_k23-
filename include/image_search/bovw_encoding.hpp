#pragma once

#include <filesystem>
#include <vector>
#include <opencv2/core.hpp>

namespace image_search {

class LocalFeatureReader;

// Compute an L2-normalized BoVW histogram
// from cached RootSIFT descriptors.
std::vector<float> encode_bovw_l2( const cv::Mat& descriptors, const cv::Mat& centers);

// Encode all cached images and save their BoVW histograms
// to bovw.f32 in the same order as images.tsv.
struct BovwEncodingTiming {
    double encoding_ms = 0;
    double io_ms = 0;
};

BovwEncodingTiming save_bovw_encodings(const LocalFeatureReader& reader, const cv::Mat& centers,
                                       const std::filesystem::path& cache_dir);

} // namespace image_search
