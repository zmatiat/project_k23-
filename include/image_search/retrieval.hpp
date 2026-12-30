#pragma once

#include <cstddef>
#include <filesystem>
#include <string>

namespace image_search {

struct RetrievalOptions {
    std::filesystem::path cache_dir;
    std::filesystem::path split_file;
    std::filesystem::path output_dir;
    std::string split;
    std::string representation;
    std::size_t distractors = 0;
    std::size_t candidates = 50;
    std::string method;
    unsigned seed = 1;
    int k = 0;
    int tables = 0;
    double width = 0;
    int probes = 0;
    int max_vectors = 0;
    int clusters = 0;
    int nprobe = 0;
    int subspaces = 0;
    int nbits = 0;
};

RetrievalOptions parse_retrieval_options(int argc, char* argv[]);
void run_retrieval(const RetrievalOptions& options);

} // namespace image_search
