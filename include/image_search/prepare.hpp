#pragma once

#include <filesystem>
#include <string>

namespace image_search {

struct PrepareOptions {
    // Required paths.
    std::filesystem::path hpatches_root;
    std::filesystem::path mirflickr_root;
    std::filesystem::path split_file;
    std::filesystem::path cache_dir;

    // RootSIFT and BoVW settings.
    int max_keypoints = 500;
    int vocab_size = 256;
    unsigned int seed = 1;

    // DINO inference settings.
    std::string device = "auto";
    int batch_size = 32;
};

// Parse the full command line, skipping argv[0] and "prepare".
PrepareOptions parse_prepare_options(int argc, char* argv[]);

// Build the five cache files or throw on failure.
void run_prepare(const PrepareOptions& options);

} // namespace image_search