#include "image_search/image_manifest.hpp"

#include <fstream>
#include <limits>
#include <stdexcept>

namespace image_search {

void ImageManifest::add_image(const std::string& id, const std::filesystem::path& path, int width, int height, std::size_t count) {
    // IDs and paths cannot contain TSV separators.
    if (id.empty() || id.find_first_of("\t\r\n") != std::string::npos) {
        throw std::invalid_argument("Invalid image ID");
    }

    if (path.empty() || path.generic_string().find_first_of("\t\r\n") != std::string::npos) {
        throw std::invalid_argument("Invalid image path");
    }

    if (width <= 0 || height <= 0) {
        throw std::invalid_argument("Invalid image dimensions");
    }

    // Every image must have a unique ID.
    if (ids_.count(id)) {
        throw std::invalid_argument("Duplicate image ID: " + id);
    }

    if (count > std::numeric_limits<std::size_t>::max() - next_start_) {
        throw std::overflow_error("Too many local features");
    }

    // Absolute paths remain valid independently of the TSV file location.
    const auto full_path = std::filesystem::absolute(path).lexically_normal();

    // Register image with its starting feature row.
    rows_.push_back({id, full_path, width, height, next_start_, count});

    ids_.insert(id);

    // Advance the offset for the next image's features.
    next_start_ += count;
}

void ImageManifest::save(const std::filesystem::path& cache_dir) const {
    std::filesystem::create_directories(cache_dir);

    std::ofstream out(cache_dir / "images.tsv", std::ios::binary | std::ios::trunc);

    if (!out) {
        throw std::runtime_error("Cannot create images.tsv");
    }

    // One image per line, six TAB-separated fields.
    for (const auto& row : rows_) {
        out << row.image_id << '\t'
            << row.path.generic_string() << '\t'
            << row.width << '\t'
            << row.height << '\t'
            << row.start << '\t'
            << row.m << '\n';
    }

    if (!out) {
        throw std::runtime_error("Error while writing images.tsv");
    }
}

} // namespace image_search