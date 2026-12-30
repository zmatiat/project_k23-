#include "image_search/prepare.hpp"
#include "image_search/dataset.hpp"
#include "image_search/local_feature_reader.hpp"
#include "image_search/local_feature_writer.hpp"
#include "image_search/sift_extract.hpp"
#include "image_search/bovw_vocabulary.hpp"
#include "image_search/bovw_encoding.hpp"
#include <cerrno>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>
#include <cstddef>
#include <iostream>
#include <charconv>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_set>

#ifndef IMAGE_SEARCH_SOURCE_DIR
#define IMAGE_SEARCH_SOURCE_DIR "."
#endif

namespace image_search {
namespace {

// Reject overflow and partially parsed values such as "500abc".
template <typename T>
T parse_integer(const std::string& flag, const std::string& text, T minimum) {
    T number{};
    const char* end = text.data() + text.size();

    const auto result =
        std::from_chars(text.data(), end, number);

    if (result.ec != std::errc{} || result.ptr != end || number < minimum) {
        throw std::invalid_argument("Invalid value for " + flag + ": " + text);
    }

    return number;
}

// Extract one image at a time.
// Only distractors may be skipped.
bool append_local_image( LocalFeatureWriter& writer, const std::string& id, const std::filesystem::path& path, int max_keypoints, bool is_distractor) {
    const auto image = load_image(path);

    auto features = extract_rootsift_features(image, max_keypoints);

    // Skip MIRFlickr images without valid features.
    if (is_distractor && features.keypoints.empty()) {
        return false;
    }

    // Enforce the requested keypoint limit.
    // Keep keypoints and descriptors aligned.
    if (features.descriptors.rows > max_keypoints) {
        features.keypoints.resize(max_keypoints);

        features.descriptors = features.descriptors.rowRange(0, max_keypoints);
    }

    // Store the original image dimensions and features.
    writer.append_image(id, path, image.size(), features);

    return true;
}

// Run one Python process for the entire image catalog.
void run_dino(const PrepareOptions& options, std::size_t image_count, const std::filesystem::path& script
) {
    std::vector<std::string> args{
        "python3",
        script.string(),
        "dino",
        "--cache", options.cache_dir.string(),
        "--device", options.device,
        "--batch-size", std::to_string(options.batch_size)
    };

    // Pass separate arguments so that paths
    // containing spaces work correctly.
    std::vector<char*> argv;

    for (auto& arg : args) {
        argv.push_back(arg.data());
    }

    argv.push_back(nullptr);

    std::cout << "Starting DINO extraction...\n" << std::flush;

    // Start the Python process.
    pid_t pid = -1;

    const int error = posix_spawnp(
        &pid,
        argv[0],
        nullptr,
        nullptr,
        argv.data(),
        environ
    );

    if (error != 0) {
        throw std::system_error( error, std::generic_category(), "Cannot start python3");
    }

    // Wait for Python to finish.
    int status = 0;

    while (waitpid(pid, &status, 0) == -1) {
        if (errno != EINTR) {
            throw std::system_error(errno, std::generic_category(), "Cannot wait for DINO");
        }
    }

    // Check whether Python terminated successfully.
    if (!WIFEXITED(status)) {
        throw std::runtime_error("DINO process terminated abnormally");
    }

    if (WEXITSTATUS(status) != 0) {
        throw std::runtime_error("DINO failed with exit code " + std::to_string(WEXITSTATUS(status)));
    }

    // Verify that dino.f32 contains exactly
    // one 384-dimensional embedding per image.
    const auto output = options.cache_dir / "dino.f32";

    constexpr std::size_t row_bytes = 384 * 4;

    if (!std::filesystem::is_regular_file(output)) {
        throw std::runtime_error("Missing dino.f32");
    }

    const auto bytes = std::filesystem::file_size(output);

    if (bytes % row_bytes != 0 || bytes / row_bytes != image_count) {

        throw std::runtime_error("dino.f32 size does not match images.tsv");
    }
}

} // anonymous namespace

LocalFeatureReader prepare_local_features(const Dataset& dataset, const PrepareOptions& options) {
    if (dataset.with_type(DatasetType::Train).empty()) {
        throw std::runtime_error("No HPatches training sequences");
    }

    // Validate HPatches sequences before writing.
    for (const auto& seq : dataset.all()) {

        if (seq.images.size() != 6) {
            throw std::runtime_error("Expected six images in " + seq.name);
        }

        for (int i = 0; i < 6; ++i) {
            if (seq.images[i].filename() !=
                std::to_string(i + 1) + ".ppm") {

                throw std::runtime_error("Unexpected image name in " + seq.name);
            }
        }
    }

    // Collect the full MIRFlickr-25K dataset.
    const auto paths = dataset.get_mirflickr_paths(options.mirflickr_root, 25000);

    if (paths.empty()) {
        throw std::runtime_error("No MIRFlickr images found");
    }

    // Protect existing cache files from being overwritten.
    for (const auto* name : {
        "local.f32", "images.tsv", "vocab.f32",
        "bovw.f32", "dino.f32"
    }) {
        if (std::filesystem::exists(options.cache_dir / name)) {
            throw std::runtime_error(
                "Cache files already exist. "
                "Choose a new -cache directory.");
        }
    }

    LocalFeatureWriter writer(options.cache_dir);

    // Process all HPatches images.
    for (const auto& seq : dataset.all()) {
        for (const auto& path : seq.images) {

            const std::string id = seq.name + "/" + path.stem().string();

            append_local_image(writer, id, path, options.max_keypoints, false
            );
        }
    }

    // Process MIRFlickr distractors.
    std::size_t kept = 0;

    for (const auto& path : paths) {
        const std::string id = "mirflickr/" + path.filename().string();

        if (append_local_image(writer, id, path, options.max_keypoints, true)) {

            ++kept;
        }
    }

    // Finalize local.f32 and images.tsv.
    writer.finish();

    std::cout << "HPatches images: "  << dataset.all().size() * 6 << '\n'  << "MIRFlickr kept: "  << kept << '\n'  << "MIRFlickr excluded: " << paths.size() - kept << '\n';

    // Reopen and validate the completed local cache.
    return LocalFeatureReader(options.cache_dir);
}

PrepareOptions parse_prepare_options(int argc, char* argv[]) {

    if (argc < 2 || std::string(argv[1]) != "prepare") {
        throw std::invalid_argument("Expected the prepare command");
    }

    PrepareOptions options;
    std::unordered_set<std::string> seen;

    // Skip the executable name and "prepare".
    // Each flag takes one value.
    for (int i = 2; i < argc; i += 2) {

        const std::string flag = argv[i];

        // Reject duplicate parameters.
        if (!seen.insert(flag).second) {
            throw std::invalid_argument("Duplicate option: " + flag);
        }

        // Every parameter must have a value.
        if (i + 1 >= argc || argv[i + 1][0] == '\0' || argv[i + 1][0] == '-') {

            throw std::invalid_argument("Missing or invalid value for " + flag);
        }

        const std::string value = argv[i + 1];

        if (flag == "-hp") {
            options.hpatches_root = value;

        } else if (flag == "-mir") {
            options.mirflickr_root = value;

        } else if (flag == "-split") {
            options.split_file = value;

        } else if (flag == "-cache") {
            options.cache_dir = value;

        } else if (flag == "-S") {
            options.max_keypoints = parse_integer(flag, value, 1);

        } else if (flag == "-vocab") {
            options.vocab_size = parse_integer(flag, value, 1);

        } else if (flag == "-seed") {
            options.seed = parse_integer(flag, value, 0u);

        } else if (flag == "-batch-size") {
            options.batch_size = parse_integer(flag, value, 1);

        } else if (flag == "-device") {

            if (value != "auto" && value != "cpu" && value != "cuda") {

                throw std::invalid_argument("Expected auto, cpu or cuda for -device");
            }

            options.device = value;

        } else {
            throw std::invalid_argument("Unknown prepare option: " + flag);
        }
    }

    // Check mandatory parameters.
    for (const std::string flag :
         {"-hp", "-mir", "-split", "-cache"}) {

        if (!seen.contains(flag)) {
            throw std::invalid_argument("Missing required option: " + flag);
        }
    }

    return options;
}

void run_prepare(const PrepareOptions& options) {
    const auto script = std::filesystem::path(IMAGE_SEARCH_SOURCE_DIR) / "neural.py";

    if (!std::filesystem::is_regular_file(script)) {
        throw std::runtime_error("Cannot find " + script.string());
    }

    // Read the split and locate all HPatches sequences.
    const Dataset dataset(options.hpatches_root, options.split_file);

    // Write images.tsv and local.f32,
    // then open the local cache.
    const auto reader = prepare_local_features(dataset, options);

    // Learn the visual vocabulary from training
    // RootSIFT descriptors only.
    const cv::Mat centers = train_bovw_vocabulary(dataset, reader, options.vocab_size, options.seed);

    // Save the trained visual vocabulary.
    save_bovw_vocabulary(options.cache_dir, centers);

    // Encode every cached image in the order of images.tsv.
    save_bovw_encodings(reader, centers, options.cache_dir);

    std::cout << "BoVW vectors: " << reader.rows().size() << ", dimensions: " << centers.rows << '\n';

    // Extract DINO embeddings for all cached images.
    run_dino(options, reader.rows().size(), script);

    std::cout << "Preparation complete.\n";
}

} // namespace image_search