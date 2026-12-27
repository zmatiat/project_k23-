#include "image_search/bovw_encoding.hpp"
#include "image_search/local_feature_reader.hpp"
#include "image_search/local_feature_writer.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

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
        ("test_bovw_encoding_" +
         std::to_string(std::random_device{}()));

    TempDir() {
        require(fs::create_directory(path),
                "Cannot create temporary directory");
    }

    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

// Create three synthetic visual words.
cv::Mat create_vocabulary() {
    cv::Mat centers = cv::Mat::zeros(3, 128, CV_32F);

    centers.at<float>(0, 0) = 1.0f;
    centers.at<float>(1, 1) = 1.0f;
    centers.at<float>(2, 2) = 1.0f;

    return centers;
}

// Create synthetic RootSIFT features.
// Each number indicates the corresponding visual word.
SiftFeatures create_features(
    std::initializer_list<int> words
) {
    SiftFeatures features;

    if (words.size() == 0) {
        return features;
    }

    features.descriptors = cv::Mat::zeros(
        static_cast<int>(words.size()),
        128,
        CV_32F
    );

    int i = 0;

    for (int word : words) {
        features.keypoints.emplace_back(
            10.0f + i,
            20.0f,
            2.0f,
            90.0f
        );

        features.descriptors.at<float>(i, word) = 1.0f;

        ++i;
    }

    return features;
}

// Compute the L2 norm of a histogram.
double l2_norm(const std::vector<float>& histogram) {
    double sum = 0.0;

    for (float value : histogram) {
        sum += static_cast<double>(value) * value;
    }

    return std::sqrt(sum);
}

void run_test() {
    TempDir temp;

    const auto cache = temp.path / "cache";

    const cv::Mat centers = create_vocabulary();

    // Test 1: Correct visual word assignment
    // and L2 normalization.
    // Raw histogram: [3, 0, 4]
    // L2 norm: 5
    // Expected histogram: [0.6, 0.0, 0.8]

    const auto featuresA =
        create_features({0, 0, 0, 2, 2, 2, 2});

    const auto histogramA =
        encode_bovw_l2(featuresA.descriptors, centers);

    require(
        histogramA.size() == 3,
        "Incorrect histogram dimensions"
    );

    require(
        std::abs(histogramA[0] - 0.6f) < 1e-6f &&
        std::abs(histogramA[1]) < 1e-6f &&
        std::abs(histogramA[2] - 0.8f) < 1e-6f,
        "Incorrect visual word assignment or normalization"
    );

    require(
        std::abs(l2_norm(histogramA) - 1.0) < 1e-6,
        "Histogram does not have unit L2 norm"
    );

    std::cout << "[OK] Visual word assignment and L2 normalization\n";


    // Test 2: All descriptors belong to the same visual word.

    const auto featuresB =
        create_features({1, 1, 1, 1});

    const auto histogramB =
        encode_bovw_l2(featuresB.descriptors, centers);

    require(
        histogramB.size() == 3 &&
        std::abs(histogramB[0]) < 1e-6f &&
        std::abs(histogramB[1] - 1.0f) < 1e-6f &&
        std::abs(histogramB[2]) < 1e-6f,
        "Incorrect single-word histogram"
    );

    std::cout << "[OK] Single visual word histogram\n";


    // Test 3: Images without descriptors produce zero histograms.

    const auto empty_features = create_features({});

    const auto empty_histogram =
        encode_bovw_l2(empty_features.descriptors, centers);

    require(
        empty_histogram.size() == 3,
        "Incorrect empty histogram dimensions"
    );

    for (float value : empty_histogram) {
        require(
            value == 0.0f,
            "Expected a zero histogram"
        );
    }

    std::cout << "[OK] Empty descriptors handled correctly\n";


    // Test 4: Reject an empty vocabulary.

    bool rejected = false;

    try {
        encode_bovw_l2(featuresA.descriptors, cv::Mat());
    }
    catch (const std::invalid_argument&) {
        rejected = true;
    }

    require(rejected, "Empty vocabulary was accepted");

    std::cout << "[OK] Empty vocabulary rejected\n";


    // Test 5: Reject invalid descriptor dimensions.

    rejected = false;

    try {
        cv::Mat invalid_descriptors =
            cv::Mat::zeros(5, 64, CV_32F);

        encode_bovw_l2(invalid_descriptors, centers);
    }
    catch (const std::invalid_argument&) {
        rejected = true;
    }

    require(
        rejected,
        "Invalid descriptor dimensions were accepted"
    );

    std::cout << "[OK] Invalid descriptor dimensions rejected\n";


    // Test 6: Reject invalid vocabulary dimensions.

    rejected = false;

    try {
        cv::Mat invalid_centers =
            cv::Mat::zeros(3, 64, CV_32F);

        encode_bovw_l2(
            featuresA.descriptors,
            invalid_centers
        );
    }
    catch (const std::invalid_argument&) {
        rejected = true;
    }

    require(
        rejected,
        "Invalid vocabulary dimensions were accepted"
    );

    std::cout << "[OK] Invalid vocabulary dimensions rejected\n";


    // Test 7: Assign a descriptor to its nearest center.
    // [0.6, 0.8, 0, ...] is closer to the second center.

    auto mixed_features = create_features({0});

    mixed_features.descriptors.at<float>(0, 0) = 0.6f;
    mixed_features.descriptors.at<float>(0, 1) = 0.8f;

    const auto mixed_histogram =
        encode_bovw_l2(mixed_features.descriptors, centers);

    require(
        mixed_histogram.size() == 3 &&
        std::abs(mixed_histogram[0]) < 1e-6f &&
        std::abs(mixed_histogram[1] - 1.0f) < 1e-6f &&
        std::abs(mixed_histogram[2]) < 1e-6f,
        "Incorrect nearest center assignment"
    );

    std::cout << "[OK] Nearest center assignment\n";


    // Test 8: Create a synthetic cache using the existing writer.

    LocalFeatureWriter writer(cache);

    writer.append_image(
        "v_bird/1",
        temp.path / "1.ppm",
        cv::Size(100, 100),
        featuresA
    );

    writer.append_image(
        "i_castle/2",
        temp.path / "2.ppm",
        cv::Size(100, 100),
        empty_features
    );

    writer.append_image(
        "im123.jpg",
        temp.path / "im123.jpg",
        cv::Size(100, 100),
        featuresB
    );

    writer.finish();

    const LocalFeatureReader reader(cache);

    require(
        reader.rows().size() == 3,
        "Unexpected number of cached images"
    );

    // Encode all cached images.
    save_bovw_encodings(reader, centers, cache);

    const auto bovw_path = cache / "bovw.f32";

    require(
        fs::exists(bovw_path),
        "bovw.f32 was not created"
    );

    // Three images, three visual words, four bytes per float.
    const std::size_t expected_bytes =
        3 * 3 * sizeof(float);

    require(
        fs::file_size(bovw_path) == expected_bytes,
        "Incorrect bovw.f32 file size"
    );

    std::cout << "[OK] Binary file creation and size\n";


    // Test 9: Verify binary contents and image order.

    std::ifstream in(bovw_path, std::ios::binary);

    require(in.is_open(), "Cannot open bovw.f32");

    const std::vector<float> expected = {
        0.6f, 0.0f, 0.8f,  // v_bird/1
        0.0f, 0.0f, 0.0f,  // i_castle/2
        0.0f, 1.0f, 0.0f   // im123.jpg
    };

    for (float expected_value : expected) {
        float value{};

        in.read(
            reinterpret_cast<char*>(&value),
            sizeof(float)
        );

        require(
            in && std::abs(value - expected_value) < 1e-6f,
            "Incorrect binary content or image order"
        );
    }

    std::cout << "[OK] Binary contents and image order\n";


    // Test 10: Default vocabulary size of 256 visual words.

    cv::Mat large_centers =
        cv::Mat::zeros(256, 128, CV_32F);

    for (int i = 0; i < 256; ++i) {
        large_centers.at<float>(i, i % 128) = 1.0f;
    }

    const auto large_histogram =
        encode_bovw_l2(
            featuresA.descriptors,
            large_centers
        );

    require(
        large_histogram.size() == 256,
        "Expected a 256-dimensional histogram"
    );

    require(
        std::abs(l2_norm(large_histogram) - 1.0) < 1e-6,
        "Incorrect normalization for 256 visual words"
    );

    std::cout << "[OK] Default vocabulary size\n";
}

} // anonymous namespace

int main() {
    try {
        run_test();

        std::cout
            << "test_bovw_encoding: ALL PASSED\n";

        return 0;
    }
    catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';

        return 1;
    }
}