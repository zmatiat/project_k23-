#pragma once

#include "image_search/image_manifest.hpp"
#include "image_search/sift_extract.hpp"

#include <filesystem>
#include <fstream>
#include <string>

namespace image_search {

class LocalFeatureWriter {
public:
    explicit LocalFeatureWriter(const std::filesystem::path& cache_dir);

    // Store one image's RootSIFT features.
    void append_image(const std::string& image_id, const std::filesystem::path& image_path, const cv::Size& image_size, const SiftFeatures& features);

    // Finish local.f32 and save images.tsv.
    void finish();

private:
    std::filesystem::path cache_dir_;
    std::ofstream local_out_;
    ImageManifest manifest_;
    bool finished_ = false;
};

} // namespace image_search