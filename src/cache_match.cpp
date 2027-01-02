#include "image_search/dataset.hpp"
#include "image_search/evaluation.hpp"
#include "image_search/homography_evaluation.hpp"
#include "image_search/local_feature_reader.hpp"
#include "image_search/matcher_evaluation.hpp"
#include "image_search/ransac.hpp"
#include "image_search/reranking.hpp"
#include "image_search/retrieval.hpp"
#include "image_search/timing.hpp"
#include "image_search/sift_matching.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <spawn.h>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <unordered_map>
#include <unordered_set>
#include <unistd.h>
#include <vector>

extern char** environ;
namespace fs = std::filesystem;

namespace {

struct Pair {
    std::string query_id;
    std::string target_id;
    int rank = 0;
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
    fs::path retrieval_tsv;
    std::size_t candidates = 50;
    fs::path hpatches;
    fs::path split;
    fs::path lightglue_path;
    std::string split_name; //validation or test 
    std::string device = "auto";
    // Classic Lowe ratio threshold
    double rho = 0.8;
    RansacOptions ransac;
};

struct MatchRow {
    // Keep the retrieval pair and rank attached to matches for later tie breaking 
    Pair pair;
    std::vector<image_search::PointMatch> matches;
    double match_ms = 0.0;
};

struct VerificationRow {
    // Carry pair identity and matcher timing alongside its ransac result
    Pair pair;
    std::size_t match_count = 0;
    double match_ms = 0.0;
    image_search::RansacResult result;
    double ransac_ms = 0.0;
};

struct QueryGroup {
    std::string query_id;
    std::vector<std::size_t> row_indices;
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
        } else if (argument == "-retrieval-tsv") {
            options.retrieval_tsv = value;
        } else if (argument == "-C") {
            options.candidates = parse_integer<std::size_t>(value, argument);
            require(options.candidates >= 10, "-C must be at least 10");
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
        } else if (argument == "-rho") {
            // Validate the classic matcher threshold passed from verify run
            options.rho = parse_time(value, argument);
            require(options.rho > 0.0 && options.rho < 1.0,
                    "-rho must be between 0 and 1");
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
            "Required arguments: -cache -out and either -pairs or -split -set");
    const bool has_pair_file = !options.pairs.empty();
    const bool has_fixed_inputs = !options.hpatches.empty() ||
                                  !options.split.empty() || split_name.has_value();
    require(has_pair_file != has_fixed_inputs,
            "Specify either -pairs or all of -hp -split -set");
    require(options.classic_tsv.empty() == options.lightglue_tsv.empty(),
            "Provide both -classic-tsv and -lg-tsv, or neither");
    require(options.classic_tsv.empty() || has_pair_file,
            "Precomputed matcher TSVs require -pairs");
    require(options.retrieval_tsv.empty() || has_pair_file,
            "-retrieval-tsv requires -pairs");
    if (has_fixed_inputs) {
        require(!options.split.empty() && split_name.has_value(),
                "Fixed mode requires -split -set; -hp is optional");
        require(*split_name == "validation" || *split_name == "test",
                "-set must be validation or test");
        options.split_name = *split_name;
    }
    require(options.device == "auto" || options.device == "cpu" ||
                options.device == "cuda",
            "-device must be auto, cpu, or cuda");
    return options;
}

std::vector<Pair> read_pairs(const fs::path& path, bool allow_empty) {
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
        require(rank >= 0 && rank <= std::numeric_limits<int>::max(),
                "Rank outside supported range in pairs.tsv line " +
                    std::to_string(line_number));
        pairs.push_back({fields[0], fields[1], static_cast<int>(rank)});
    }
    require(!input.bad(), "Error reading pairs file: " + path.string());
    require(allow_empty || !pairs.empty(), "Pairs file contains no pairs: " + path.string());

    std::unordered_map<std::string, std::unordered_set<std::string>> targets_by_query;
    for (const auto& pair : pairs) {
        require(targets_by_query[pair.query_id].insert(pair.target_id).second,
                "Duplicate target " + pair.target_id + " for query " +
                    pair.query_id + " in pairs.tsv");
    }
    return pairs;
}
// index prepared image records by ID to look up cached features and source paths
using CacheImageIndex =
    std::unordered_map<std::string, const image_search::ImageManifestRow*>;

CacheImageIndex index_cache_images(
    const std::vector<image_search::ImageManifestRow>& cache_rows) {
    CacheImageIndex index;
    index.reserve(cache_rows.size());
    for (const auto& row : cache_rows) {
        index.emplace(row.image_id, &row);
    }
    return index;
}

//resolve relative manifest paths against the cache ,preserve absolute paths.
fs::path cached_image_path(const Options& options,
                           const image_search::ImageManifestRow& row) {
    fs::path path = row.path;
    if (path.is_relative()) {
        path = options.cache / path;
    }
    return fs::absolute(path).lexically_normal();
}

//use -hp when supplied (otherwise find the sequence beside its cached I1 image)
fs::path fixed_sequence_directory(
    const Options& options, const CacheImageIndex& cache_images,
    const std::string& sequence_name) {
    if (!options.hpatches.empty()) {
        return options.hpatches / sequence_name;
    }
    const auto query = cache_images.find(sequence_name + "/1");
    require(query != cache_images.end(),
            "Missing cached image for fixed query " + sequence_name + "/1");
    return cached_image_path(options, *query->second).parent_path();
}

// build the fixed protocol: 23 queries, each paired with views I2 through I6.
std::vector<Pair> make_fixed_pairs(
    const Options& options,
    const std::vector<image_search::ImageManifestRow>& cache_rows) {
    const image_search::Dataset dataset(options.split);
    const auto type = options.split_name == "validation"
                          ? image_search::DatasetType::Validation
                          : image_search::DatasetType::Test;
    const auto sequences = dataset.with_type(type);
    require(!sequences.empty(), "No sequences in requested split");
    require(sequences.size() == 23,
            "Fixed mode requires the complete 23-query split");

    const auto cache_images = index_cache_images(cache_rows);
    std::vector<Pair> pairs;
    pairs.reserve(sequences.size() * 5);
    for (const auto* sequence : sequences) {
        std::array<const image_search::ImageManifestRow*, 6> views{};
        for (int view = 1; view <= 6; ++view) {
            const auto image = cache_images.find(
                sequence->name + "/" + std::to_string(view));
            require(image != cache_images.end(),
                    "Missing cached view " + std::to_string(view) +
                        " for fixed sequence " + sequence->name);
            views[static_cast<std::size_t>(view - 1)] = image->second;
        }

        const fs::path sequence_directory =
            fixed_sequence_directory(options, cache_images, sequence->name);
        // without -hp, all cached views must share the directory containing H_1_j files.
        if (options.hpatches.empty()) {
            for (int view = 1; view <= 6; ++view) {
                const auto image_path = cached_image_path(
                    options, *views[static_cast<std::size_t>(view - 1)]);
                require(image_path.parent_path() == sequence_directory,
                        "Cached image paths do not share a sequence directory for " +
                            sequence->name);
            }
        }

        const std::string query_id = sequence->name + "/1";
        for (int image = 2; image <= 6; ++image) {
            // Validate h_gt before including this prescribed pair in the run
            const fs::path homography_path =
                sequence_directory / ("H_1_" + std::to_string(image));
            require(fs::is_regular_file(homography_path),
                    "Missing fixed-mode homography: " +
                        homography_path.string());
            require(image_search::read_ground_truth_homography(
                        homography_path.c_str()).has_value(),
                    "Invalid fixed-mode homography: " +
                        homography_path.string());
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
        MatchRow parsed{pair, {}, match_ms};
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
        results.push_back({row.pair, row.matches.size(), row.match_ms,
                           std::move(result), elapsed_ms});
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
        const auto& verification = verifications[i];
        output << verification.pair.query_id << '\t'
               << verification.pair.target_id << '\t'
               << (verification.result.success ? 1 : 0) << '\t'
               << verification.result.inliers_count << '\t';
        if (verification.result.success) {
            output << std::setprecision(9) << verification.result.median_error;
        } else {
            output << "NA";
        }
        output << '\t' << std::setprecision(9) << verification.match_ms << '\t'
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

std::vector<QueryGroup> group_candidates(
    const std::vector<VerificationRow>& rows) {
    // Store row indices so each querys original targets remain addressable after sorting
    std::vector<QueryGroup> groups;
    std::unordered_map<std::string, std::size_t> group_index;
    for (std::size_t row = 0; row < rows.size(); ++row) {
        const auto& query_id = rows[row].pair.query_id;
        auto [found, inserted] = group_index.emplace(query_id, groups.size());
        if (inserted) {
            groups.push_back({query_id, {}});
        }
        groups[found->second].row_indices.push_back(row);
    }
    return groups;
}

std::vector<std::vector<std::size_t>> rerank_candidates(
    const std::vector<VerificationRow>& rows,
    const std::vector<QueryGroup>& groups,
    std::vector<double>& rerank_ms) {
    require(rows.size() <=
                static_cast<std::size_t>(std::numeric_limits<int>::max()),
            "Too many candidate rows to rerank");
    std::vector<std::vector<std::size_t>> order_by_group;
    order_by_group.reserve(groups.size());

    for (const auto& group : groups) {
        const auto start = image_search::TimingClock::now();
        std::vector<image_search::CandidateResult> candidates;
        candidates.reserve(group.row_indices.size());
        std::unordered_set<std::string> original_targets;
        for (const std::size_t row_index : group.row_indices) {
            require(row_index < rows.size(), "Invalid input candidate row index");
            const auto& row = rows[row_index];
            require(row.pair.query_id == group.query_id,
                    "Candidate row belongs to the wrong query group");
            require(original_targets.insert(row.pair.target_id).second,
                    "Duplicate target in query group " + group.query_id);
            require(row.match_count <=
                        static_cast<std::size_t>(std::numeric_limits<int>::max()),
                    "Too many matches to rerank for " + row.pair.target_id);
            candidates.push_back({
                // CandidateResult uses an integer ID, map it back to this row after sorting
                static_cast<int>(row_index),
                row.pair.rank,
                static_cast<int>(row.match_count),
                row.result.success ? row.result.inliers_count : 0,
                row.result.success ? row.result.median_error
                                   : std::numeric_limits<double>::max(),
                row.result.success
            });
        }

        image_search::sort_candidates(candidates);

        require(candidates.size() == group.row_indices.size(),
                "Reranking changed the number of candidates for " +
                    group.query_id);
        std::unordered_set<std::string> reranked_targets;
        std::vector<std::size_t> order;
        order.reserve(candidates.size());
        for (const auto& candidate : candidates) {
            require(candidate.image_id >= 0 &&
                        static_cast<std::size_t>(candidate.image_id) < rows.size(),
                    "Reranking returned an invalid candidate mapping");
            const auto row_index = static_cast<std::size_t>(candidate.image_id);
            const auto& row = rows[row_index];
            require(row.pair.query_id == group.query_id &&
                        row.pair.rank == candidate.initial_rank,
                    "Reranking lost the original rank or query mapping");
            require(reranked_targets.insert(row.pair.target_id).second,
                    "Reranking duplicated target " + row.pair.target_id);
            order.push_back(row_index);
        }
        require(reranked_targets == original_targets,
                "Reranking changed the candidate targets for " + group.query_id);
        //validate a true permutation not just a correctly sized ranking
        order_by_group.push_back(std::move(order));
        rerank_ms.push_back(image_search::elapsed_ms(start));
    }
    return order_by_group;
}

void write_reranked_file(
    const fs::path& path, const std::vector<QueryGroup>& groups,
    const std::vector<std::vector<std::size_t>>& order_by_group,
    const std::vector<VerificationRow>& rows) {
    require(groups.size() == order_by_group.size(),
            "Query and reranked group counts differ");
    std::ofstream output(path, std::ios::trunc);
    require(output.is_open(), "Cannot create reranked output: " + path.string());
    for (std::size_t group_index = 0; group_index < groups.size(); ++group_index) {
        const auto& order = order_by_group[group_index];
        for (std::size_t after_rank = 0; after_rank < order.size(); ++after_rank) {
            require(order[after_rank] < rows.size(),
                    "Invalid candidate index in reranked output");
            const auto& row = rows[order[after_rank]];
            require(row.pair.query_id == groups[group_index].query_id,
                    "Reranked output contains a candidate from another query");
            // Retain input rank and emit the new rank (1-based) for later result serialization
            output << row.pair.query_id << '\t' << row.pair.target_id << '\t'
                   << row.pair.rank << '\t' << after_rank + 1 << '\t'
                   << (row.result.success ? 1 : 0) << '\t'
                   << (row.result.success ? row.result.inliers_count : 0) << '\t';
            if (row.result.success) {
                output << std::setprecision(9) << row.result.median_error;
            } else {
                output << "NA";
            }
            output << '\n';
            require(static_cast<bool>(output),
                    "Failed writing reranked output: " + path.string());
        }
    }
}

std::vector<image_search::RetrievalMetrics> read_retrieval_metrics(
    const Options& options, const std::vector<Pair>& pairs) {
    std::unordered_map<std::string, std::size_t> counts;
    for (const auto& pair : pairs) {
        require(pair.rank > 0 && static_cast<std::size_t>(pair.rank) == ++counts[pair.query_id],
                "Expected consecutive 1-based ranks for " + pair.query_id);
    }

    std::ifstream input(options.retrieval_tsv);
    require(input.is_open(), "Cannot open " + options.retrieval_tsv.string());
    std::vector<image_search::RetrievalMetrics> metrics;
    std::unordered_set<std::string> seen;
    std::string line;
    while (std::getline(input, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const auto fields = split_tsv(line);
        require(fields.size() == 8, "Expected eight fields in retrieval.tsv");
        const auto& id = fields[0];
        require(id.size() > 2 && id.ends_with("/1") && seen.insert(id).second,
                "Invalid or duplicate query ID in retrieval.tsv: " + id);
        const auto count = parse_integer<std::size_t>(fields[1], "candidate count");
        require(count <= options.candidates && count == counts[id],
                "Candidate count differs from pairs.tsv or exceeds -C for " + id);
        counts.erase(id);
        auto fraction = [&](std::size_t column, const std::string& name) {
            const double value = parse_time(fields[column], name);
            require(value <= 1.0, name + " outside [0,1] for " + id);
            return value;
        };
        metrics.push_back({id, count, fraction(2, "Recall@C"), fraction(3, "ANN overlap@C"),
                           fraction(4, "Recall@5 before"), fraction(5, "Recall@10 before"),
                           fraction(6, "AP@10 before"),
                           parse_time(fields[7], "search time")});
    }
    require(!input.bad() && !metrics.empty(), "Cannot read query metrics from retrieval.tsv");
    require(counts.empty(), "pairs.tsv contains queries missing from retrieval.tsv");
    return metrics;
}

void write_query_metrics(const Options& options,
                         const std::vector<image_search::RetrievalMetrics>& initial,
                         const std::vector<QueryGroup>& groups,
                         const std::array<const std::vector<VerificationRow>*, 2>& verifications,
                         const std::array<const std::vector<std::vector<std::size_t>>*, 2>& orders,
                         const std::array<const std::vector<double>*, 2>& rerank_ms) {
    std::unordered_map<std::string, std::size_t> group_by_id;
    for (std::size_t i = 0; i < groups.size(); ++i) group_by_id.emplace(groups[i].query_id, i);
    std::ofstream queries(options.output / "queries.tsv");
    std::ofstream summary(options.output / "summary-retrieval.csv");
    require(queries.is_open() && summary.is_open(), "Cannot create retrieval evaluation outputs");
    queries << std::setprecision(std::numeric_limits<double>::max_digits10);
    summary << std::setprecision(std::numeric_limits<double>::max_digits10)
            << "matcher,queries,C,queries_with_fewer_than_C,mean_recall_C,mean_ann_overlap_C,"
               "mean_R5_before,mean_R10_before,mAP10_before,mean_R5_after,mean_R10_after,mAP10_after,"
               "mean_search_ms,mean_match_ms,mean_verify_ms,mean_total_ms\n";

    constexpr std::array matchers{"classic", "lg"};
    std::array<std::array<double, 12>, 2> sums{};
    std::size_t short_lists = 0;
    const std::vector<std::size_t> relevant{0, 1, 2, 3, 4};
    for (const auto& before : initial) {
        short_lists += before.candidates < options.candidates;
        const auto group = group_by_id.find(before.query_id);
        const auto prefix = before.query_id.substr(0, before.query_id.size() - 1);
        for (std::size_t matcher = 0; matcher < matchers.size(); ++matcher) {
            std::vector<std::size_t> ranked_views;
            double match_ms = 0.0;
            double verify_ms = 0.0;
            if (group != group_by_id.end()) {
                const auto group_index = group->second;
                verify_ms = rerank_ms[matcher]->at(group_index);
                for (auto index : orders[matcher]->at(group_index)) {
                    const auto& row = verifications[matcher]->at(index);
                    match_ms += row.match_ms;
                    verify_ms += row.ransac_ms;
                    const auto& target = row.pair.target_id;
                    // IDs 0..4 encode this query's five HPatches target views.
                    const bool related = target.size() == prefix.size() + 1 &&
                        target.starts_with(prefix) && target.back() >= '2' && target.back() <= '6';
                    ranked_views.push_back(related ? static_cast<std::size_t>(target.back() - '2') : 5);
                }
            }
            const std::array values{
                before.recall_c, before.ann_overlap_c, before.r5_before, before.r10_before,
                before.ap10_before, image_search::recall_at_k(ranked_views, relevant, 5),
                image_search::recall_at_k(ranked_views, relevant, 10),
                image_search::precision_at_k(ranked_views, relevant, 10), before.search_ms,
                match_ms, verify_ms, before.search_ms + match_ms + verify_ms
            };
            //reject non-finite metrics or timings before writing the query row
            require(std::all_of(values.begin(), values.end(), [](double value) {
                        return std::isfinite(value) && value >= 0.0;
                    }),
                    "Retrieval metrics or stage times are invalid for " +
                        before.query_id);
            queries << before.query_id << '\t' << matchers[matcher] << '\t' << before.candidates;
            for (std::size_t column = 0; column < values.size(); ++column) {
                queries << '\t' << values[column];
                sums[matcher][column] += values[column];
            }
            queries << '\t' << (before.candidates < options.candidates ? 1 : 0)
                    << '\n';
        }
    }
    for (std::size_t matcher = 0; matcher < matchers.size(); ++matcher) {
        summary << matchers[matcher] << ',' << initial.size() << ',' << options.candidates << ',' << short_lists;
        for (double sum : sums[matcher]) summary << ',' << sum / initial.size();
        summary << '\n';
    }
    queries.close();
    summary.close();
    require(queries && summary, "Failed writing retrieval evaluation outputs");
}

// keep per-pair measurements and aggregates for both matchers in fixed mode.
struct FixedSplitEvaluation {
    std::array<std::vector<image_search::FixedPairMetrics>, 2> pair_metrics;
    std::array<image_search::FixedSplitMetrics, 2> summaries;
};

//score prescribed pairs against h_gt after matching and ransac have completed
FixedSplitEvaluation evaluate_fixed_split(
    const Options& options, const std::vector<Pair>& pairs,
    const std::vector<MatchRow>& classic_rows,
    const std::vector<VerificationRow>& classic_verifications,
    const std::vector<MatchRow>& lightglue_rows,
    const std::vector<VerificationRow>& lightglue_verifications,
    const std::vector<image_search::ImageManifestRow>& cache_rows) {
    constexpr std::size_t expected_queries = 23;
    constexpr std::size_t expected_pairs = expected_queries * 5;
    require(pairs.size() == expected_pairs,
            "Fixed mode must evaluate all 115 prescribed pairs");
    require(classic_rows.size() == pairs.size() &&
                lightglue_rows.size() == pairs.size() &&
                classic_verifications.size() == pairs.size() &&
                lightglue_verifications.size() == pairs.size(),
            "Fixed-mode matcher and verification row counts differ");

    std::unordered_map<std::string, cv::Size> image_sizes;
    const auto cache_images = index_cache_images(cache_rows);
    for (const auto& row : cache_rows) {
        image_sizes.emplace(row.image_id, cv::Size(row.width, row.height));
    }

    FixedSplitEvaluation evaluation;
    evaluation.pair_metrics[0].reserve(expected_pairs);
    evaluation.pair_metrics[1].reserve(expected_pairs);
    const std::array<const std::vector<MatchRow>*, 2> matcher_rows{
        &classic_rows, &lightglue_rows};
    const std::array<const std::vector<VerificationRow>*, 2> verifications{
        &classic_verifications, &lightglue_verifications};

    std::unordered_set<std::string> query_ids;
    for (std::size_t pair_index = 0; pair_index < pairs.size(); ++pair_index) {
        const auto& pair = pairs[pair_index];
        query_ids.insert(pair.query_id);
        require(pair.query_id.ends_with("/1"),
                "Fixed-mode query must be view 1: " + pair.query_id);
        const auto slash = pair.target_id.find_last_of('/');
        require(slash != std::string::npos &&
                    pair.target_id.substr(0, slash) ==
                        pair.query_id.substr(0, pair.query_id.find_last_of('/')),
                "Fixed-mode target must belong to its query sequence");
        const int target_view = parse_integer<int>(
            pair.target_id.substr(slash + 1), "fixed target view");
        require(target_view >= 2 && target_view <= 6 &&
                    pair.rank == target_view - 1,
                "Invalid fixed-mode target rank for " + pair.target_id);

        const auto size = image_sizes.find(pair.query_id);
        require(size != image_sizes.end(),
                "Missing cached image dimensions for " + pair.query_id);
        const std::string sequence_name =
            pair.query_id.substr(0, pair.query_id.find_last_of('/'));
        const fs::path homography_path =
            fixed_sequence_directory(options, cache_images, sequence_name) /
            ("H_1_" + std::to_string(target_view));
        const auto ground_truth =
            image_search::read_ground_truth_homography(homography_path.c_str());
        require(ground_truth.has_value(),
                "Missing or invalid ground-truth homography: " +
                    homography_path.string());

        for (std::size_t matcher = 0; matcher < matcher_rows.size(); ++matcher) {
            const auto& match_row = matcher_rows[matcher]->at(pair_index);
            const auto& verification = verifications[matcher]->at(pair_index);
            require(match_row.pair.query_id == pair.query_id &&
                        match_row.pair.target_id == pair.target_id &&
                        verification.pair.query_id == pair.query_id &&
                        verification.pair.target_id == pair.target_id,
                    "Fixed-mode matcher rows do not match the prescribed pair order");
            auto metrics = image_search::evaluate_fixed_pair(
                match_row.matches, match_row.match_ms, verification.result,
                verification.ransac_ms, *ground_truth, size->second,
                options.ransac.tau);
            evaluation.pair_metrics[matcher].push_back(std::move(metrics));
        }
    }

    require(query_ids.size() == expected_queries,
            "Fixed mode must evaluate 23 distinct queries");
    for (std::size_t matcher = 0; matcher < evaluation.pair_metrics.size(); ++matcher) {
        evaluation.summaries[matcher] =
            image_search::summarize_fixed_pairs(evaluation.pair_metrics[matcher]);
        require(evaluation.summaries[matcher].pair_count == expected_pairs,
                "Fixed evaluation did not account for all 115 pairs");
    }
    return evaluation;
}

//rates use every pair, each mean omits its own undefined values
void print_fixed_split_summary(const FixedSplitEvaluation& evaluation) {
    constexpr std::array matcher_names{"classic", "lightglue"};
    std::cout << "Fixed evaluation (retrieval and reranking skipped): "
              << evaluation.pair_metrics[0].size() << " pairs across 23 queries\n";
    for (std::size_t matcher = 0; matcher < matcher_names.size(); ++matcher) {
        const auto& summary = evaluation.summaries[matcher];
        std::cout << matcher_names[matcher]
                  << " valid homography rate: "
                  << summary.valid_homography_rate
                  << ", success rate (<5 px): "
                  << summary.success_rate
                  << ", mean GT-match fraction: ";
        if (summary.mean_ground_truth_match_fraction) {
            std::cout << *summary.mean_ground_truth_match_fraction;
        } else std::cout << "NA";
        std::cout << ", mean estimated-match fraction: ";
        if (summary.mean_inlier_fraction) std::cout << *summary.mean_inlier_fraction;
        else std::cout << "NA";
        std::cout << ", mean corner error: ";
        if (summary.mean_corner_error) std::cout << *summary.mean_corner_error;
        else std::cout << "NA";
        std::cout << '\n';
    }
}

void run_batch(const Options& options) {
    fs::create_directories(options.output);
    // The manifest provides cached features and source paths for fixed mode pairs
    const image_search::LocalFeatureReader reader(options.cache);
    const fs::path pairs_path = options.pairs.empty()
                                    ? options.output / "pairs.tsv"
                                    : options.pairs;
    const std::vector<Pair> pairs = options.pairs.empty()
                                        ? make_fixed_pairs(options, reader.rows())
                                        : read_pairs(options.pairs, !options.retrieval_tsv.empty());
    const auto initial = options.retrieval_tsv.empty()
        ? std::vector<image_search::RetrievalMetrics>{} : read_retrieval_metrics(options, pairs);
    if (options.pairs.empty()) {
        write_pairs(pairs_path, pairs);
    }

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
            // Apply the configured Lowe ratio to the cached descriptors.
            const auto matches =
                image_search::match_sift(query, target, options.rho);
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
    if (options.lightglue_tsv.empty() && pairs.empty()) {
        std::ofstream empty(options.output / "lg.tsv");
        empty.close();
        require(static_cast<bool>(empty), "Cannot create empty lg.tsv");
    } else if (options.lightglue_tsv.empty()) {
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
    // The fixed list is evaluated pair-by-pair against ground truth, without retrieval reranking.
    if (options.pairs.empty()) {
        const auto fixed_evaluation =
            evaluate_fixed_split(options, pairs, classic_rows, classic_verifications,
                                 lightglue_rows, lightglue_verifications,
                                 reader.rows());
        print_fixed_split_summary(fixed_evaluation);
    }
    // rank each matchers copy of the same query/target/rank groups independently
    const auto classic_groups = group_candidates(classic_verifications);
    const auto lightglue_groups = group_candidates(lightglue_verifications);
    require(classic_groups.size() == lightglue_groups.size(),
            "Matcher query group counts differ");
    for (std::size_t group = 0; group < classic_groups.size(); ++group) {
        require(classic_groups[group].query_id == lightglue_groups[group].query_id &&
                    classic_groups[group].row_indices.size() ==
                        lightglue_groups[group].row_indices.size(),
                "Matcher candidate groups differ");
        for (std::size_t candidate = 0;
             candidate < classic_groups[group].row_indices.size(); ++candidate) {
            const auto& classic_pair =
                classic_verifications[classic_groups[group].row_indices[candidate]].pair;
            const auto& lightglue_pair =
                lightglue_verifications[lightglue_groups[group].row_indices[candidate]].pair;
            require(classic_pair.target_id == lightglue_pair.target_id &&
                        classic_pair.rank == lightglue_pair.rank,
                    "Matchers do not share the same original candidate list");
        }
    }
    if (!options.pairs.empty()) {
        std::vector<double> classic_rerank_ms, lightglue_rerank_ms;
        const auto classic_order = rerank_candidates(classic_verifications, classic_groups, classic_rerank_ms);
        const auto lightglue_order = rerank_candidates(lightglue_verifications, lightglue_groups, lightglue_rerank_ms);
        write_reranked_file(options.output / "reranked-classic.tsv",
                            classic_groups, classic_order, classic_verifications);
        write_reranked_file(options.output / "reranked-lg.tsv",
                            lightglue_groups, lightglue_order, lightglue_verifications);
        if (!initial.empty()) {
            write_query_metrics(options, initial, classic_groups,
                                {&classic_verifications, &lightglue_verifications},
                                {&classic_order, &lightglue_order},
                                {&classic_rerank_ms, &lightglue_rerank_ms});
        }
    }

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
