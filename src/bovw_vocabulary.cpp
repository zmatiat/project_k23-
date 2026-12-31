#include "image_search/bovw_vocabulary.hpp"
#include "image_search/dataset.hpp"
#include "image_search/kmeans.hpp"
#include "image_search/timing.hpp"
#include "image_search/local_feature_reader.hpp"

#include <bit>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace image_search {

namespace {

constexpr int DESCRIPTOR_SIZE = 128;
constexpr int IMAGES_PER_SEQUENCE = 6;

// The cache uses little-endian float32.
static_assert(sizeof(float) == 4);
static_assert(std::numeric_limits<float>::is_iec559);
static_assert(std::endian::native == std::endian::little);

} // anonymous namespace

cv::Mat train_bovw_vocabulary(const Dataset& dataset, const LocalFeatureReader& reader, int vocab_size, unsigned int seed, int max_iters, double* feature_load_ms) {
    // Validate training parameters.
    constexpr int max_rows = std::numeric_limits<int>::max();

    if (vocab_size <= 0 || vocab_size > max_rows / DESCRIPTOR_SIZE || max_iters <= 0) {
        throw std::invalid_argument("Invalid vocabulary size or k-means iteration limit");
    }

    // Only HPatches training sequences are used.
    const auto training = dataset.with_type(DatasetType::Train);

    if (training.empty()) {
        throw std::runtime_error("No HPatches training sequences");
    }

    // Prevent duplicate sequences and data leakage.
    std::unordered_set<std::string> seen;

    for (const auto& seq : dataset.all()) {
        if (!seen.insert(seq.name).second) {
            throw std::runtime_error("Duplicate sequence in split: " + seq.name);
        }
    }

    // Collect all cached training RootSIFT descriptors.
    cv::Mat descriptors;

    for (const auto* seq : training) {
        for (int view = 1; view <= IMAGES_PER_SEQUENCE; ++view) {
            const std::string id = seq->name + "/" + std::to_string(view);

            const auto start = TimingClock::now();
            const auto features = reader.load_features(id);
            if (feature_load_ms) *feature_load_ms += elapsed_ms(start);
            const auto& block = features.descriptors;

            // Skip images without valid descriptors.
            if (block.empty()) {
                continue;
            }

            // Prevent overflow when adding descriptor rows.
            if (block.rows > max_rows - descriptors.rows) {
                throw std::overflow_error("Too many training descriptors for cv::Mat");
            }

            // RootSIFT has already been applied during extraction.
            descriptors.push_back(block);
        }
    }

    // K-means requires at least one descriptor per cluster.
    if (descriptors.rows < vocab_size) {
        throw std::runtime_error("Not enough training descriptors for vocabulary");
    }

    // Train the visual vocabulary using the existing k-means.
    return train_kmeans(descriptors, vocab_size, seed, max_iters);
}

void save_bovw_vocabulary(const std::filesystem::path& cache_dir, const cv::Mat& centers) {
    // Validate the vocabulary matrix.
    if (centers.empty() || centers.cols != DESCRIPTOR_SIZE || centers.type() != CV_32FC1) {
        throw std::invalid_argument("Invalid vocabulary matrix");
    }

    // Check all center values before writing.
    for (int i = 0; i < centers.rows; ++i) {
        const float* center = centers.ptr<float>(i);

        for (int j = 0; j < centers.cols; ++j) {
            if (!std::isfinite(center[j]) || center[j] < 0.0f) {
                throw std::runtime_error("Invalid vocabulary center value");
            }
        }
    }
    std::filesystem::create_directories(cache_dir);
    std::ofstream out(cache_dir / "vocab.f32", std::ios::binary | std::ios::trunc);

    if (!out) {
        throw std::runtime_error("Cannot open vocab.f32");
    }

    // Write one visual word per row, without a header.
    for (int i = 0; i < centers.rows; ++i) {
        out.write(reinterpret_cast<const char*>(centers.ptr<float>(i)), DESCRIPTOR_SIZE * sizeof(float));
       
    }

    out.close();

    if (!out) {
        throw std::runtime_error("Failed to write vocab.f32");
    }
}   
} // namespace image_search
