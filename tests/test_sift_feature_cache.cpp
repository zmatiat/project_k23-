#include "image_search/sift_feature_cache.hpp"

#include <opencv2/core/persistence.hpp>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>

namespace {

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template <typename Function>
void expect_failure(Function operation) {
    bool failed = false;
    try { operation(); }
    catch (const std::runtime_error&) { failed = true; }
    check(failed, "Expected invalid cache data or I/O failure to be rejected");
}

// Each run owns a fresh temporary directory; no dataset files are changed.
struct TemporaryDirectory {
    std::filesystem::path path;
    TemporaryDirectory() {
        std::string pattern = (std::filesystem::temp_directory_path() /
                               "k23_sift_cache_XXXXXX").string();
        const char* created = ::mkdtemp(pattern.data());
        if (!created) throw std::runtime_error("Cannot create test directory");
        path = created;
    }
    ~TemporaryDirectory() {
        std::error_code ignored;
        std::filesystem::remove_all(path, ignored);
    }
};

void check_round_trip(const std::filesystem::path& path,
                      const image_search::CachedSiftFeatures& original) {
    image_search::save_sift_features(path, original);
    const auto loaded = image_search::load_sift_features(path);
    check(loaded.image_id == original.image_id, "Image ID changed");
    check(loaded.image_size == original.image_size, "Image dimensions changed");
    const auto& expected = original.features;
    const auto& actual = loaded.features;
    check(actual.keypoints.size() == expected.keypoints.size(), "Feature count changed");
    for (std::size_t i = 0; i < expected.keypoints.size(); ++i) {
        const auto& a = expected.keypoints[i];
        const auto& b = actual.keypoints[i];
        check(a.pt == b.pt && a.size == b.size && a.angle == b.angle &&
              a.response == b.response && a.octave == b.octave &&
              a.class_id == b.class_id, "Keypoint fields or order changed");
    }
    if (expected.descriptors.empty()) {
        check(actual.descriptors.empty(), "Empty descriptors changed");
    } else {
        check(actual.descriptors.type() == expected.descriptors.type() &&
              actual.descriptors.size() == expected.descriptors.size(),
              "Descriptor type or dimensions changed");
        check(cv::norm(actual.descriptors, expected.descriptors, cv::NORM_INF) == 0.0,
              "Descriptor values or row order changed");
    }
}

// Bypass the save validator to test validation of externally corrupted files.
void write_unchecked(const std::filesystem::path& path,
                     const image_search::CachedSiftFeatures& entry, int version = 1) {
    cv::FileStorage file(path.string(), cv::FileStorage::WRITE);
    file << "format_version" << version << "algorithm" << "SIFT"
         << "image_id" << entry.image_id
         << "width" << entry.image_size.width << "height" << entry.image_size.height
         << "keypoints" << entry.features.keypoints
         << "descriptors" << entry.features.descriptors;
}

} // namespace

int main(int argc, char** argv) {
    try {
        TemporaryDirectory directory;
        const auto file = directory.path / "features.yml.gz";
        image_search::CachedSiftFeatures entry;
        entry.image_id = "hpatches/synthetic/1";
        entry.image_size = {640, 480};
        entry.features.keypoints = {
            cv::KeyPoint(10.25f, 20.5f, 3.5f, 45.5f, 0.125f, 2, 7),
            cv::KeyPoint(30.75f, 40.125f, 5.25f, -1.0f, 0.25f, 3, 8)
        };
        // A non-contiguous matrix checks that row strides are handled correctly.
        cv::Mat storage(2, 130, CV_32F);
        cv::randu(storage, 0.0, 255.0);
        entry.features.descriptors = storage.colRange(1, 129);
        check_round_trip(file, entry);
        check_round_trip(directory.path / "features.yml", entry);

        auto empty = entry;
        empty.features = {};
        check_round_trip(file, empty);

        auto invalid = entry;
        invalid.features.keypoints.pop_back();
        expect_failure([&] { image_search::save_sift_features(file, invalid); });
        write_unchecked(file, invalid);
        expect_failure([&] { image_search::load_sift_features(file); });

        invalid = entry;
        invalid.features.descriptors = cv::Mat::zeros(2, 127, CV_32F);
        expect_failure([&] { image_search::save_sift_features(file, invalid); });
        write_unchecked(file, invalid);
        expect_failure([&] { image_search::load_sift_features(file); });

        invalid = entry;
        entry.features.descriptors.convertTo(invalid.features.descriptors, CV_64F);
        expect_failure([&] { image_search::save_sift_features(file, invalid); });

        invalid = entry;
        invalid.image_size.width = 0;
        expect_failure([&] { image_search::save_sift_features(file, invalid); });
        invalid = entry;
        invalid.image_id.clear();
        expect_failure([&] { image_search::save_sift_features(file, invalid); });
        invalid = entry;
        invalid.features.descriptors = entry.features.descriptors.clone();
        invalid.features.descriptors.at<float>(0, 0) = std::numeric_limits<float>::quiet_NaN();
        expect_failure([&] { image_search::save_sift_features(file, invalid); });

        write_unchecked(file, entry, 99);
        expect_failure([&] { image_search::load_sift_features(file); });
        const auto broken = directory.path / "broken.yml";
        std::ofstream(broken) << "not a valid cache";
        expect_failure([&] { image_search::load_sift_features(broken); });
        std::ofstream(broken) << "%YAML:1.0\nformat_version: 1\nalgorithm: SIFT\n";
        expect_failure([&] { image_search::load_sift_features(broken); });
        expect_failure([&] { image_search::load_sift_features(directory.path / "missing.yml"); });
        expect_failure([&] { image_search::save_sift_features(
            directory.path / "missing" / "file.yml", entry); });

        // Optionally exercise actual extraction and serialization together.
        if (argc == 2) {
            const auto image = image_search::load_image(argv[1]);
            check_round_trip(file, {"hpatches/real/1", image.size(),
                                   image_search::extract_sift_features(image)});
        }
        std::cout << "SIFT feature cache tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
}
