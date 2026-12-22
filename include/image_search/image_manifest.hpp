#pragma once
#include <filesystem>
#include <vector>
#include <cstddef>
#include <string>
#include <unordered_set>

namespace image_search {

    // Information about one image in images.tsv
    struct ImageManifestRow {
        std::string image_id; 
        std::filesystem::path path;
        int width;
        int height;
        std::size_t start;
        std::size_t m;
    };

    class ImageManifest {
    public:
        // Register an image and its number of RootSIFT keypoints.
        void add_image(const std::string& id, const std::filesystem::path& path, int width, int height, std::size_t count);

        // Write all registered images to cache/images.tsv.
        void save(const std::filesystem::path& cache_dir) const;

        const std::vector<ImageManifestRow>& rows() const { return rows_; }

    private:
        std::vector<ImageManifestRow> rows_;
        std::unordered_set<std::string> ids_; 

        // First available row in the future local.f32
        std::size_t next_start_ = 0;
    };

} // namespace image_search
