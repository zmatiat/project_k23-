#include "image_search/dataset.hpp"
#include "image_search/local_feature_reader.hpp"
#include "image_search/ransac.hpp"
#include "image_search/sift_matching.hpp"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <spawn.h>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <unordered_map>
#include <unistd.h>
#include <vector>

extern char** environ;
namespace fs = std::filesystem;

namespace {

struct Pair {
    std::string query_id;
    std::string target_id;
    std::size_t rank = 0;
};

struct RansacOptions {
    double tau = 3.0;
    int max_iterations = 2000;
    double confidence = 0.99;
    bool adaptive = true;
    unsigned int seed = 1;
};

struct Options {
    fs::path cache;
    fs::path pairs;   // Optional path to a pairs.tsv file (if empty fixed mode is used)
    fs::path output;
    fs::path classic_tsv;
    fs::path lightglue_tsv;
    fs::path hpatches;
    fs::path split;
    fs::path lightglue_path;
    std::string split_name; //validation or test 
    std::string device = "auto";
    RansacOptions ransac;
};

struct MatchRow {
    std::string query_id;
    std::string target_id;
    std::vector<image_search::PointMatch> matches;
    double match_ms = 0.0;
};

struct VerificationRow {
    image_search::RansacResult result;
    double ransac_ms = 0.0;
};

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

std::vector<std::string> split_tsv(const std::string& line) {
    std::vector<std::string> fields;
    std::size_t start = 0;
    while (true) {
        const auto tab = line.find('\t', start);
        fields.push_back(line.substr(
            start, tab == std::string::npos ? tab : tab - start));
        if (tab == std::string::npos) {
            return fields;
        }
        start = tab + 1;
    }
}

template <typename T>
T parse_integer(const std::string& text, const std::string& field) {
    T value{};
    const auto [end, error] =
        std::from_chars(text.data(), text.data() + text.size(), value);
    require(!text.empty() && error == std::errc{} &&
                end == text.data() + text.size(),
            "Invalid " + field + ": " + text);
    return value;
}

double parse_time(const std::string& text, const std::string& field) {
    std::size_t consumed = 0;
    double value = 0.0;
    try {
        value = std::stod(text, &consumed);
    } catch (const std::exception&) {
        throw std::runtime_error("Invalid " + field + ": " + text);
    }
    require(consumed == text.size() && std::isfinite(value) && value >= 0.0,
            "Invalid " + field + ": " + text);
    return value;
}

//pairs and fixed modes are mutually exclusive but both require -cache and -out
Options parse_options(int argc, char** argv) {
    Options options;
    std::optional<std::string> split_name;
    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];
        require(i + 1 < argc, "Missing value for " + argument);
        const std::string value = argv[++i];
        if (argument == "-cache") {
            options.cache = value;
        } else if (argument == "-pairs") {
            options.pairs = value;
        } else if (argument == "-out") {
            options.output = value;
        } else if (argument == "-classic-tsv") {
            options.classic_tsv = value;
        } else if (argument == "-lg-tsv") {
            options.lightglue_tsv = value;
        } else if (argument == "-hp") {
            options.hpatches = value;
        } else if (argument == "-split") {
            options.split = value;
        } else if (argument == "-set") {
            split_name = value;
        } else if (argument == "-device") {
            options.device = value;
        } else if (argument == "-lightglue-path") {
            options.lightglue_path = value;
        } else if (argument == "-tau") {
            options.ransac.tau = parse_time(value, argument);
            require(options.ransac.tau > 0.0, "-tau must be positive");
        } else if (argument == "-T") {
            options.ransac.max_iterations = parse_integer<int>(value, argument);
            require(options.ransac.max_iterations > 0, "-T must be positive");
        } else if (argument == "-p") {
            options.ransac.confidence = parse_time(value, argument);
            require(options.ransac.confidence > 0.0 &&
                        options.ransac.confidence < 1.0,
                    "-p must be between 0 and 1");
        } else if (argument == "-adaptive") {
            const int adaptive = parse_integer<int>(value, argument);
            require(adaptive == 0 || adaptive == 1,
                    "-adaptive must be 0 or 1");
            options.ransac.adaptive = adaptive == 1;
        } else if (argument == "-seed") {
            options.ransac.seed = parse_integer<unsigned int>(value, argument);
        } else {
            throw std::invalid_argument("Unknown argument: " + argument);
        }
    }

    require(!options.cache.empty() && !options.output.empty(),
            "Required arguments: -cache -out and either -pairs or -hp -split -set");
    const bool has_pair_file = !options.pairs.empty();
    const bool has_fixed_inputs = !options.hpatches.empty() ||
                                  !options.split.empty() || split_name.has_value();
    require(has_pair_file != has_fixed_inputs,
            "Specify either -pairs or all of -hp -split -set");
    require(options.classic_tsv.empty() == options.lightglue_tsv.empty(),
            "Provide both -classic-tsv and -lg-tsv, or neither");
    require(options.classic_tsv.empty() || has_pair_file,
            "Precomputed matcher TSVs require -pairs");
    if (has_fixed_inputs) {
        require(!options.hpatches.empty() && !options.split.empty() &&
                    split_name.has_value(),
                "Fixed mode requires -hp -split -set");
        require(*split_name == "validation" || *split_name == "test",
                "-set must be validation or test");
        options.split_name = *split_name;
    }
    require(options.device == "auto" || options.device == "cpu" ||
                options.device == "cuda",
            "-device must be auto, cpu, or cuda");
    return options;
}

std::vector<Pair> read_pairs(const fs::path& path) {
    std::ifstream input(path);
    require(input.is_open(), "Cannot open pairs file: " + path.string());

    std::vector<Pair> pairs;
    std::string line;
    std::size_t line_number = 0;
    while (std::getline(input, line)) {
        ++line_number;
        //tolerate windows style line endings in pairs.tsv
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        const auto fields = split_tsv(line);
        require(fields.size() == 3 && !fields[0].empty() && !fields[1].empty(),
                "pairs.tsv line " + std::to_string(line_number) +
                    " must contain query_id, target_id, rank");
        const auto rank = parse_integer<long long>(
            fields[2], "rank in pairs.tsv line " + std::to_string(line_number));
        require(rank >= 0, "Negative rank in pairs.tsv line " +
                               std::to_string(line_number));
        pairs.push_back({fields[0], fields[1], static_cast<std::size_t>(rank)});
    }
    require(!input.bad(), "Error reading pairs file: " + path.string());
    require(!pairs.empty(), "Pairs file contains no pairs: " + path.string());
    return pairs;
}
// for every sequence in the requested split create five pairs with the first image as query and the remaining five images as targets
//expecting 115 pairs 
std::vector<Pair> make_fixed_pairs(const Options& options) {
    const image_search::Dataset dataset(options.hpatches, options.split);
    const auto type = options.split_name == "validation"
                          ? image_search::DatasetType::Validation
                          : image_search::DatasetType::Test;
    const auto sequences = dataset.with_type(type);
    require(!sequences.empty(), "No sequences in requested split");

    std::vector<Pair> pairs;
    pairs.reserve(sequences.size() * 5);
    for (const auto* sequence : sequences) {
        require(sequence->images.size() == 6,
                "Expected six images in fixed-mode sequence " + sequence->name);
        const std::string query_id = sequence->name + "/1";
        for (std::size_t image = 2; image <= 6; ++image) {
            pairs.push_back(
                {query_id, sequence->name + "/" + std::to_string(image), image - 1});
        }
    }
    return pairs;
}

void write_pairs(const fs::path& path, const std::vector<Pair>& pairs) {
    std::ofstream output(path, std::ios::trunc);
    require(output.is_open(), "Cannot create pairs file: " + path.string());
    for (const auto& pair : pairs) {
        output << pair.query_id << '\t' << pair.target_id << '\t' << pair.rank
               << '\n';
    }
    require(static_cast<bool>(output), "Failed writing pairs file: " + path.string());
}

//run a Python script with the given arguments wait for it to finish and throw an exception if it fails
void run_python(const std::vector<std::string>& arguments) {
    std::vector<char*> argv;
    argv.reserve(arguments.size() + 1);
    for (const auto& argument : arguments) {
        argv.push_back(const_cast<char*>(argument.c_str()));
    }
    argv.push_back(nullptr);

    pid_t process = -1;
    const int spawn_error =
        posix_spawnp(&process, argv[0], nullptr, nullptr, argv.data(), environ);
    if (spawn_error != 0) {
        throw std::runtime_error(
            "Cannot start Python: " + std::string(std::strerror(spawn_error)));
    }

    int status = 0;
    pid_t finished = -1;
    do {
        finished = waitpid(process, &status, 0);
    } while (finished == -1 && errno == EINTR);
    require(finished != -1 && WIFEXITED(status) && WEXITSTATUS(status) == 0,
            "neural.py LightGlue run did not complete successfully");
}

//load all feature maps and share them across pairs 
using FeatureMap = std::unordered_map<std::string, image_search::SiftFeatures>;

const image_search::SiftFeatures& get_features(
    const FeatureMap& features, const std::string& image_id) {
    const auto found = features.find(image_id);
    require(found != features.end(), "Missing cached features for " + image_id);
    return found->second;
}
// Read and validate all matcher rows, preserving their indices and elapsed times.
std::vector<MatchRow> read_match_file(
    const fs::path& path, const std::vector<Pair>& pairs,
    const FeatureMap& features) {
    std::ifstream input(path);
    require(input.is_open(), "Cannot open matcher output: " + path.string());

    std::vector<MatchRow> rows;
    rows.reserve(pairs.size());
    std::string line;
    for (std::size_t row = 0; row < pairs.size(); ++row) {
        require(static_cast<bool>(std::getline(input, line)),
                "Missing matcher output row " + std::to_string(row + 1) +
                    " in " + path.string());
        const auto fields = split_tsv(line);
        const auto& pair = pairs[row];
        require(fields.size() >= 4 && fields[0] == pair.query_id &&
                    fields[1] == pair.target_id,
                "Matcher output IDs or order do not match pairs.tsv at row " +
                    std::to_string(row + 1) + " in " + path.string());
        const std::size_t count =
            parse_integer<std::size_t>(fields[2], "match count");
        require(count <= (fields.size() - 4) / 2 &&
                    fields.size() == 4 + 2 * count,
                "Malformed K/2K fields in matcher output row " +
                    std::to_string(row + 1) + " in " + path.string());
        const double match_ms = parse_time(fields[3], "matcher time");

        const auto& query = get_features(features, pair.query_id);
        const auto& target = get_features(features, pair.target_id);
        MatchRow parsed{pair.query_id, pair.target_id, {}, match_ms};
        parsed.matches.reserve(count);
        for (std::size_t match = 0; match < count; ++match) {
            const auto query_index =
                parse_integer<std::size_t>(fields[4 + 2 * match], "query index");
            const auto target_index =
                parse_integer<std::size_t>(fields[5 + 2 * match], "target index");
            require(query_index < query.keypoints.size() &&
                        target_index < target.keypoints.size(),
                    "Out-of-range keypoint index in matcher output row " +
                        std::to_string(row + 1) + " in " + path.string());
            parsed.matches.push_back({
                query.keypoints[query_index].pt,
                target.keypoints[target_index].pt,
                query_index,
                target_index
            });
        }
        rows.push_back(std::move(parsed));
    }
    require(!std::getline(input, line),
            "Matcher output contains extra rows: " + path.string());
    require(!input.bad(), "Error reading matcher output: " + path.string());
    return rows;
}

std::vector<VerificationRow> verify_matches(
    const std::vector<MatchRow>& rows, const RansacOptions& options) {
    std::vector<VerificationRow> results;
    results.reserve(rows.size());
    for (const auto& row : rows) {
        const auto start = std::chrono::steady_clock::now();
        auto result = image_search::run_ransac(
            row.matches, options.tau, options.max_iterations,
            options.confidence, options.adaptive, options.seed);
        const double elapsed_ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - start)
                                      .count();
        require(std::isfinite(elapsed_ms) && elapsed_ms >= 0.0,
                "RANSAC produced an invalid elapsed time");
        results.push_back({std::move(result), elapsed_ms});
    }
    return results;
}

void write_verification_file(
    const fs::path& path, const std::vector<MatchRow>& matches,
    const std::vector<VerificationRow>& verifications) {
    require(matches.size() == verifications.size(),
            "Matcher and RANSAC result counts differ");
    std::ofstream output(path, std::ios::trunc);
    require(output.is_open(), "Cannot create RANSAC output: " + path.string());
    for (std::size_t i = 0; i < matches.size(); ++i) {
        const auto& row = matches[i];
        const auto& verification = verifications[i];
        output << row.query_id << '\t' << row.target_id << '\t'
               << (verification.result.success ? 1 : 0) << '\t'
               << verification.result.inliers_count << '\t';
        if (verification.result.success) {
            output << std::setprecision(9) << verification.result.median_error;
        } else {
            output << "NA";
        }
        output << '\t' << std::setprecision(9) << row.match_ms << '\t'
               << verification.ransac_ms;
        if (verification.result.success) {
            for (double value : verification.result.H.val) {
                output << '\t' << std::setprecision(17) << value;
            }
        } else {
            for (int i = 0; i < 9; ++i) {
                output << "\tNA";
            }
        }
        output << '\n';
        require(static_cast<bool>(output),
                "Failed writing RANSAC output: " + path.string());
    }
}

void run_batch(const Options& options) {
    fs::create_directories(options.output);
    const fs::path pairs_path = options.pairs.empty()
                                    ? options.output / "pairs.tsv"
                                    : options.pairs;
    const std::vector<Pair> pairs = options.pairs.empty()
                                        ? make_fixed_pairs(options)
                                        : read_pairs(options.pairs);
    if (options.pairs.empty()) {
        write_pairs(pairs_path, pairs);
    }

    const image_search::LocalFeatureReader reader(options.cache);
    FeatureMap features;
    for (const auto& pair : pairs) {
        if (!features.contains(pair.query_id)) {
            features.emplace(pair.query_id, reader.load_features(pair.query_id));
        }
        if (!features.contains(pair.target_id)) {
            features.emplace(pair.target_id, reader.load_features(pair.target_id));
        }
    }
    if (options.classic_tsv.empty()) {
        const fs::path classic_path = options.output / "classic.tsv";
        std::ofstream classic(classic_path, std::ios::trunc);
        require(classic.is_open(), "Cannot create " + classic_path.string());
        for (const auto& pair : pairs) {
            const auto& query = get_features(features, pair.query_id);
            const auto& target = get_features(features, pair.target_id);
            const auto start = std::chrono::steady_clock::now();
            const auto matches = image_search::match_sift(query, target);
            const double elapsed_ms = std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - start)
                                          .count();
            require(std::isfinite(elapsed_ms) && elapsed_ms >= 0.0,
                    "Classic matcher produced an invalid elapsed time");
            classic << pair.query_id << '\t' << pair.target_id << '\t'
                    << matches.size() << '\t' << std::setprecision(9) << elapsed_ms;
            for (const auto& match : matches) {
                classic << '\t' << match.query_index << '\t' << match.candidate_index;
            }
            classic << '\n';
            require(static_cast<bool>(classic),
                    "Failed writing " + classic_path.string());
        }
        classic.close();
        require(!classic.fail(), "Failed closing " + classic_path.string());
    }
    if (options.lightglue_tsv.empty()) {
        const fs::path script =
            fs::path(IMAGE_SEARCH_SOURCE_DIR) / "neural.py";
        std::vector<std::string> python_args{
            "python3", script.string(), "lightglue",
            "--cache", options.cache.string(),
            "--device", options.device,
            "--pairs", pairs_path.string(),
            "--out", (options.output / "lg.tsv").string()
        };
        if (!options.lightglue_path.empty()) {
            python_args.push_back("--lightglue-path");
            python_args.push_back(options.lightglue_path.string());
        }
        run_python(python_args);
    }

    const fs::path classic_path = options.classic_tsv.empty()
                                     ? options.output / "classic.tsv"
                                     : options.classic_tsv;
    const fs::path lightglue_path = options.lightglue_tsv.empty()
                                        ? options.output / "lg.tsv"
                                        : options.lightglue_tsv;
    const auto classic_rows = read_match_file(classic_path, pairs, features);
    const auto lightglue_rows = read_match_file(lightglue_path, pairs, features);
    const auto classic_verifications =
        verify_matches(classic_rows, options.ransac);
    const auto lightglue_verifications =
        verify_matches(lightglue_rows, options.ransac);
    write_verification_file(options.output / "ransac-classic.tsv",
                            classic_rows, classic_verifications);
    write_verification_file(options.output / "ransac-lg.tsv",
                            lightglue_rows, lightglue_verifications);

    const auto classic_successes = std::count_if(
        classic_verifications.begin(), classic_verifications.end(),
        [](const auto& item) { return item.result.success; });
    const auto lightglue_successes = std::count_if(
        lightglue_verifications.begin(), lightglue_verifications.end(),
        [](const auto& item) { return item.result.success; });

    std::cout << "Validated " << pairs.size()
              << " pair rows and ran RANSAC for both matchers.\n"
              << "RANSAC successes: classic " << classic_successes << '/'
              << pairs.size() << ", LightGlue " << lightglue_successes << '/'
              << pairs.size() << '\n'
              << "Results: " << options.output << '\n';
}

}  // namespace

int main(int argc, char** argv) try {
    run_batch(parse_options(argc, argv));
    return 0;
} catch (const std::exception& error) {
    std::cerr << "Error: " << error.what() << '\n';
    return 1;
}
