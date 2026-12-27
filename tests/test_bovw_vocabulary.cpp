#include "image_search/bovw_vocabulary.hpp"
#include "image_search/dataset.hpp"
#include "image_search/local_feature_reader.hpp"
#include "image_search/local_feature_writer.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;
using namespace image_search;

namespace {

// Check a test condition.
void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

// Create a temporary directory for the test files.
struct TempDir {
    fs::path path = fs::temp_directory_path() /
        ("test_bovw_" + std::to_string(std::random_device{}()));

    TempDir() {
        require(fs::create_directory(path),
                "Cannot create temporary directory");
    }

    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

// Create synthetic RootSIFT features with unit L2 norm.
SiftFeatures create_features(int type, int count) {
    SiftFeatures features;

    if (count == 0) {
        return features;
    }

    features.descriptors =
        cv::Mat::zeros(count, 128, CV_32F);

    for (int i = 0; i < count; ++i) {

        features.keypoints.emplace_back(
            10.0f + i, 20.0f, 2.0f, 90.0f
        );

        float* d = features.descriptors.ptr<float>(i);

        if (type == 0) {
            d[0] = 0.6f;
            d[1] = 0.8f;
        }
        else if (type == 1) {
            d[2] = 1.0f;
        }
        else {
            // Used only by validation, test and distractor images.
            d[127] = 1.0f;
        }
    }

    return features;
}

void run_test() {
    TempDir temp;

    const auto hp = temp.path / "hpatches";
    const auto split = temp.path / "split.txt";
    const auto cache = temp.path / "cache";

    // Create three synthetic HPatches sequences.
    for (const auto& name :
         {"i_train", "v_val", "v_test"}) {

        fs::create_directories(hp / name);

        for (int view = 1; view <= 6; ++view) {
            std::ofstream placeholder(
                hp / name / (std::to_string(view) + ".ppm")
            );
        }
    }

    // Create a synthetic split file.
    std::ofstream(split)
        << "i_train train\n"
        << "v_val validation\n"
        << "v_test test\n";

    Dataset dataset(hp, split);
        LocalFeatureWriter writer(cache);

    // Helper function to store synthetic image features.
    auto add = [&](const std::string& id,
                   int type, int count) {

        writer.append_image(
            id,
            hp / (id + ".ppm"),
            cv::Size(100, 100),
            create_features(type, count)
        );
    };

    // Mix training and non-training images in cache order.
    add("v_val/1",   2, 4);
    add("i_train/6", 1, 1);
    add("v_test/2",  2, 3);
    add("i_train/4", 1, 1);
    add("i_train/2", 0, 1);
    add("im123.jpg", 2, 5);
    add("i_train/5", 1, 1);
    add("i_train/1", 0, 2);
    add("i_train/3", 0, 0);

    writer.finish();

    const LocalFeatureReader reader(cache);
        // Test 1: Train a vocabulary with one cluster.
    const auto mean =
        train_bovw_vocabulary(dataset, reader, 1);

    const float* p = mean.ptr<float>(0);

    require(
        std::abs(p[0] - 0.3f) < 1e-6f &&
        std::abs(p[1] - 0.4f) < 1e-6f &&
        std::abs(p[2] - 0.5f) < 1e-6f &&
        p[127] == 0.0f,
        "Incorrect training descriptor mean"
    );

    std::cout << "[OK] Training-only vocabulary\n";

        // Test 2: Check vocabulary dimensions.
    const auto centers =
        train_bovw_vocabulary(dataset, reader, 2, 1);

    require(
        centers.rows == 2 &&
        centers.cols == 128 &&
        centers.type() == CV_32F,
        "Invalid vocabulary dimensions or type"
    );

    std::cout << "[OK] Vocabulary dimensions\n";

    // Test 3: Same seed should produce the same centers.
    const auto centers_again =
        train_bovw_vocabulary(dataset, reader, 2, 1);

    require(
        cv::norm(centers, centers_again, cv::NORM_INF) < 1e-6,
        "Vocabulary is not reproducible"
    );

    std::cout << "[OK] Reproducibility\n";
        // Test 4: Save and verify the binary vocabulary.
    save_bovw_vocabulary(cache, centers);

    const auto vocab_path = cache / "vocab.f32";

    require(
        fs::exists(vocab_path),
        "vocab.f32 was not created"
    );

    require(
        fs::file_size(vocab_path) == 2 * 128 * sizeof(float),
        "Incorrect vocabulary file size"
    );

    std::ifstream in(vocab_path, std::ios::binary);

    require(in.is_open(), "Cannot open vocab.f32");

    // Check that every stored value matches the original center.
    for (int i = 0; i < centers.rows; ++i) {
        for (int j = 0; j < centers.cols; ++j) {

            float value{};

            in.read(
                reinterpret_cast<char*>(&value),
                sizeof(float)
            );

            require(
                in && value == centers.at<float>(i, j),
                "Incorrect vocabulary binary content"
            );
        }
    }

    std::cout << "[OK] Vocabulary binary storage\n";
        // Test 5: Reject invalid vocabulary sizes.
    bool rejected = false;

    try {
        train_bovw_vocabulary(dataset, reader, 0);
    }
    catch (const std::invalid_argument&) {
        rejected = true;
    }

    require(rejected, "Zero vocabulary size was accepted");

    // Only six training descriptors are available.
    rejected = false;

    try {
        train_bovw_vocabulary(dataset, reader, 7);
    }
    catch (const std::runtime_error&) {
        rejected = true;
    }

    require(rejected, "Too many clusters were accepted");

    std::cout << "[OK] Invalid vocabulary sizes rejected\n";
        // Test 6: Missing training images must be detected.
    std::ofstream(split) << "v_val train\n";

    Dataset missing_dataset(hp, split);

    rejected = false;

    try {
        train_bovw_vocabulary(missing_dataset, reader, 1);
    }
    catch (const std::out_of_range&) {
        rejected = true;
    }

    require(rejected, "Missing training image was ignored");

    std::cout << "[OK] Missing training image detected\n";
}

} // anonymous namespace

int main() {
    try {
        run_test();

        std::cout
            << "test_bovw_vocabulary: ALL PASSED\n";

        return 0;
    }
    catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';

        return 1;
    }
}