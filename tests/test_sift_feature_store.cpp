#include "image_search/sift_feature_store.hpp"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template <typename Function>
void expect_failure(Function operation) {
    bool failed = false;
    try { operation(); }
    catch (const std::runtime_error&) { failed = true; }
    check(failed, "Expected invalid cache data to be rejected");
}

struct TemporaryDirectory {
    std::filesystem::path path;
    TemporaryDirectory() {
        std::string pattern = (std::filesystem::temp_directory_path() /
                               "k23_feature_store_XXXXXX").string();
        const char* created = ::mkdtemp(pattern.data());
        if (!created) throw std::runtime_error("Cannot create test directory");
        path = created;
    }
    ~TemporaryDirectory() {
        std::error_code ignored;
        std::filesystem::remove_all(path, ignored);
    }
};

// A tiny PGM fixture makes the test independent of external datasets.
void write_image(const std::filesystem::path& path, bool blank = false) {
    std::ofstream file(path, std::ios::binary);
    file << "P5\n96 96\n255\n";
    for (int y = 0; y < 96; ++y) {
        for (int x = 0; x < 96; ++x) {
            const unsigned char value = blank ? 120 : (((x / 12 + y / 12) % 2) ? 255 : 0);
            file.put(static_cast<char>(value));
        }
    }
}

void check_equal(const image_search::CachedSiftFeatures& a,
                 const image_search::CachedSiftFeatures& b) {
    check(a.image_id == b.image_id && a.image_size == b.image_size, "Metadata changed");
    check(a.features.keypoints.size() == b.features.keypoints.size(), "Keypoints changed");
    for (std::size_t i = 0; i < a.features.keypoints.size(); ++i) {
        const auto& x = a.features.keypoints[i];
        const auto& y = b.features.keypoints[i];
        check(x.pt == y.pt && x.size == y.size && x.angle == y.angle &&
              x.response == y.response && x.octave == y.octave && x.class_id == y.class_id,
              "Keypoint fields changed");
    }
    if (a.features.descriptors.empty()) {
        check(b.features.descriptors.empty(), "Empty features changed");
    } else {
        check(cv::norm(a.features.descriptors, b.features.descriptors, cv::NORM_INF) == 0,
              "Descriptors changed");
    }
}

} // namespace

int main() {
    try {
        using image_search::SiftFeatureStore;
        TemporaryDirectory directory;
        const auto source = directory.path / "image.pgm";
        const auto cache = directory.path / "cache";
        write_image(source);

        SiftFeatureStore cold(cache);
        const auto first = cold.get(source, "hpatches/test/1");
        check(!first.features.descriptors.empty(), "Checkerboard should have features");
        check(cold.cache_hits() == 0 && cold.extractions() == 1, "Cold-cache counters wrong");

        // A fresh store simulates another process, not an in-memory cache.
        SiftFeatureStore warm(cache);
        check_equal(first, warm.get(source, "hpatches/test/1"));
        check(warm.cache_hits() == 1 && warm.extractions() == 0, "Cache not reused");

        // Moving the source preserves reuse; content, rather than path, keys it.
        const auto moved = directory.path / "moved.pgm";
        std::filesystem::copy_file(source, moved);
        check_equal(first, warm.get(moved, "hpatches/test/1"));
        check(warm.cache_hits() == 2, "Moved source did not reuse cache");

        SiftFeatureStore disabled;
        check_equal(first, disabled.get(source, "hpatches/test/1"));
        disabled.get(source, "hpatches/test/1");
        check(disabled.cache_hits() == 0 && disabled.extractions() == 2,
              "Disabled cache should extract every time");

        // Changed image bytes with the same ID must not reuse old features.
        write_image(source, true);
        const auto changed = warm.get(source, "hpatches/test/1");
        check(changed.features.descriptors.empty(), "Changed source used stale features");
        check(warm.extractions() == 1, "Changed source was not extracted");
        check_equal(changed, warm.get(source, "hpatches/test/1"));
        check(warm.cache_hits() == 3, "Empty features were not cached");

        expect_failure([&] { warm.get(source, "../escape"); });
        expect_failure([&] { warm.get(source, "/absolute"); });
        expect_failure([&] { warm.get(directory.path / "missing.pgm", "hpatches/missing/1"); });

        // A malformed existing entry must fail visibly rather than be reused.
        std::filesystem::path entry_path;
        for (const auto& item : std::filesystem::directory_iterator(cache / "hpatches/test")) {
            const auto entry = image_search::load_sift_features(item.path());
            if (entry.features.descriptors.empty()) entry_path = item.path();
        }
        check(!entry_path.empty(), "Expected cache file missing");
        auto wrong_id = changed;
        wrong_id.image_id = "hpatches/wrong/1";
        image_search::save_sift_features(entry_path, wrong_id);
        expect_failure([&] { warm.get(source, "hpatches/test/1"); });
        std::ofstream(entry_path, std::ios::binary) << "broken cache";
        expect_failure([&] { warm.get(source, "hpatches/test/1"); });

        std::cout << "SIFT feature store tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
}
