#include "image_search/bovw_encoding.hpp"
#include "image_search/local_feature_reader.hpp"
#include "image_search/representation.hpp"
#include "image_search/timing.hpp"

#include <bit>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace image_search {

namespace {

constexpr int DESCRIPTOR_SIZE = 128;

// The cache uses little-endian float32.
static_assert(sizeof(float) == 4);
static_assert(std::numeric_limits<float>::is_iec559);
static_assert(std::endian::native == std::endian::little);

} // anonymous namespace

std::vector<float> encode_bovw_l2(
    const cv::Mat& descriptors,
    const cv::Mat& centers
) {
    // Validate the visual vocabulary.
    if (centers.empty() ||
        centers.cols != DESCRIPTOR_SIZE ||
        centers.type() != CV_32FC1) {

        throw std::invalid_argument(
            "Invalid vocabulary matrix"
        );
    }

    // Validate non-empty RootSIFT descriptors.
    if (!descriptors.empty() &&
        (descriptors.cols != DESCRIPTOR_SIZE ||
         descriptors.type() != CV_32FC1)) {

        throw std::invalid_argument(
            "Invalid RootSIFT descriptor matrix"
        );
    }

    // Reuse the existing BoVW implementation.
    const std::vector<double> histogram =
        compute_bovw_from_descriptors(descriptors, centers);

    // Compute the squared L2 norm.
    double norm_squared = 0.0;

    for (double value : histogram) {
        if (!std::isfinite(value) || value < 0.0) {
            throw std::runtime_error(
                "Invalid BoVW histogram value"
            );
        }

        norm_squared += value * value;
    }

    // Initialize the output histogram with zeros.
    std::vector<float> normalized(histogram.size(), 0.0f);

    // Images without descriptors produce a zero histogram.
    if (norm_squared == 0.0) {
        return normalized;
    }

    // Apply L2 normalization.
    const double norm = std::sqrt(norm_squared);

    for (std::size_t i = 0; i < histogram.size(); ++i) {
        normalized[i] =
            static_cast<float>(histogram[i] / norm);
    }

    return normalized;
}

BovwEncodingTiming save_bovw_encodings(
    const LocalFeatureReader& reader,
    const cv::Mat& centers,
    const std::filesystem::path& cache_dir
) {
    // Validate the vocabulary before creating the output file.
    if (centers.empty() ||
        centers.cols != DESCRIPTOR_SIZE ||
        centers.type() != CV_32FC1) {

        throw std::invalid_argument(
            "Invalid vocabulary matrix"
        );
    }

    BovwEncodingTiming timing;
    auto start = TimingClock::now();
    // Create the cache directory if needed.
    std::filesystem::create_directories(cache_dir);

    std::ofstream out(
        cache_dir / "bovw.f32",
        std::ios::binary | std::ios::trunc
    );

    if (!out) {
        throw std::runtime_error(
            "Cannot open bovw.f32"
        );
    }
    timing.io_ms += elapsed_ms(start);

    // Preserve the image order of images.tsv.
    const auto& rows = reader.rows();

    for (std::size_t i = 0; i < rows.size(); ++i) {

        // Load cached RootSIFT features for one image.
        start = TimingClock::now();
        const auto features = reader.load_features(i);
        timing.io_ms += elapsed_ms(start);

        // Compute the L2-normalized BoVW histogram.
        start = TimingClock::now();
        const auto histogram =
            encode_bovw_l2(features.descriptors, centers);
        timing.encoding_ms += elapsed_ms(start);

        // Write one histogram per image without a header.
        start = TimingClock::now();
        out.write(
            reinterpret_cast<const char*>(histogram.data()),
            histogram.size() * sizeof(float)
        );
        timing.io_ms += elapsed_ms(start);

        if (!out) {
            throw std::runtime_error(
                "Error while writing bovw.f32"
            );
        }
    }

    start = TimingClock::now();
    out.close();
    timing.io_ms += elapsed_ms(start);

    if (out.fail()) {
        throw std::runtime_error(
            "Failed to close bovw.f32"
        );
    }
    return timing;
}

} // namespace image_search
