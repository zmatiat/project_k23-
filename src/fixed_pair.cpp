#include "image_search/dataset.hpp"
#include "image_search/homography_evaluation.hpp"
#include "image_search/local_feature_reader.hpp"
#include "image_search/local_feature_writer.hpp"
#include "image_search/ransac.hpp"
#include "image_search/sift_extract.hpp"
#include "image_search/sift_matching.hpp"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdlib>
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
#include <unistd.h>
#include <vector>

extern char** environ;
namespace fs = std::filesystem;

namespace {

struct Options {
    fs::path hpatches;
    fs::path split;
    fs::path output;
    fs::path lightglue_path;
    std::string sequence;
    int target = 2;            // j in [2,6]
    std::string device = "auto";
    double rho = 0.8;
    double tau = 3.0;
    int max_iterations = 2000;
    double confidence = 0.99;
    bool adaptive = true;
    unsigned int seed = 1;
};

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

int parse_int(const std::string& text, const std::string& option) {
    int value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    require(error == std::errc{} && end == text.data() + text.size(),
            "Invalid integer for " + option + ": " + text);
    return value;
}

double parse_real(const std::string& text, const std::string& option) {
    std::size_t consumed = 0;
    const double value = std::stod(text, &consumed);
    require(consumed == text.size(), "Invalid number for " + option + ": " + text);
    return value;
}

Options parse_options(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];
        if (i + 1 >= argc) throw std::invalid_argument("Missing value for " + argument);
        const std::string value = argv[++i];
        if (argument == "-hp") options.hpatches = value;
        else if (argument == "-split") options.split = value;
        else if (argument == "-sequence") options.sequence = value;
        else if (argument == "-target") options.target = parse_int(value, argument);
        else if (argument == "-out") options.output = value;
        else if (argument == "-lightglue-path") options.lightglue_path = value;
        else if (argument == "-device") options.device = value;
        else if (argument == "-rho") options.rho = parse_real(value, argument);
        else if (argument == "-tau") options.tau = parse_real(value, argument);
        else if (argument == "-T") options.max_iterations = parse_int(value, argument);
        else if (argument == "-p") options.confidence = parse_real(value, argument);
        else if (argument == "-adaptive") {
            const int adaptive = parse_int(value, argument);
            require(adaptive == 0 || adaptive == 1, "-adaptive must be 0 or 1");
            options.adaptive = adaptive == 1;
        } else if (argument == "-seed") {
            const int seed = parse_int(value, argument);
            require(seed >= 0, "-seed must be nonnegative");
            options.seed = static_cast<unsigned int>(seed);
        } else {
            throw std::invalid_argument("Unknown argument: " + argument);
        }
    }
    require(!options.hpatches.empty() && !options.split.empty() &&
            !options.sequence.empty() && !options.output.empty(),
            "Required arguments: -hp -split -sequence -target -out");
    require(options.target >= 2 && options.target <= 6, "-target must be from 2 through 6");
    require(options.device == "auto" || options.device == "cpu" || options.device == "cuda",
            "-device must be auto, cpu, or cuda");
    require(std::isfinite(options.rho) && options.rho > 0.0 && options.rho < 1.0,
            "-rho must be between 0 and 1");
    require(std::isfinite(options.tau) && options.tau > 0.0, "-tau must be positive");
    require(options.max_iterations > 0, "-T must be positive");
    require(std::isfinite(options.confidence) &&
            options.confidence > 0.0 && options.confidence < 1.0,
            "-p must be between 0 and 1");
    return options;
}

// Runs python3 and waits for it to complete. Non zero exit or signal is an error .
//  waitpid retries on EINTR
void run_python(const std::vector<std::string>& arguments) {
    std::vector<char*> argv;
    argv.reserve(arguments.size() + 1);
    for (const auto& argument : arguments) argv.push_back(const_cast<char*>(argument.c_str()));
    argv.push_back(nullptr);
    pid_t process = -1;
    const int spawn_error = posix_spawnp(&process, argv[0], nullptr, nullptr, argv.data(), environ);
    if (spawn_error != 0) {
        throw std::runtime_error("Cannot start Python: " + std::string(std::strerror(spawn_error)));
    }
    int status = 0;
    pid_t finished;
    do {
        finished = waitpid(process, &status, 0);
    } while (finished == -1 && errno == EINTR);
    if (finished == -1 || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        throw std::runtime_error("neural.py LightGlue run did not complete successfully");
    }
}

std::vector<std::string> split_tsv(const std::string& line) {
    std::vector<std::string> fields;
    std::size_t start = 0;
    while (true) {
        const auto tab = line.find('\t', start);
        fields.push_back(line.substr(start, tab == std::string::npos ? tab : tab - start));
        if (tab == std::string::npos) return fields;
        start = tab + 1;
    }
}

std::size_t parse_size(const std::string& text, const std::string& field) {
    std::size_t value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    require(error == std::errc{} && end == text.data() + text.size(),
            "Invalid " + field + " in matcher TSV");
    return value;
}

double parse_double(const std::string& text, const std::string& field) {
    std::size_t consumed = 0;
    const double value = std::stod(text, &consumed);
    require(consumed == text.size() && std::isfinite(value) && value >= 0.0,
            "Invalid " + field + " in matcher TSV");
    return value;
}

// Reads the single-row lg.tsv: query_id target_id K ms i0 j0 ... i_{K-1} j_{K-1}.
// enforces ids match, exactly one row, K consistent with field count, and
// indices in bounds of the cache.
std::vector<image_search::PointMatch> read_match_row(
    const fs::path& path, const std::string& query_id, const std::string& target_id,
    const image_search::SiftFeatures& query, const image_search::SiftFeatures& target,
    double& match_ms) {
    std::ifstream input(path);
    require(input.is_open(), "Cannot open matcher output: " + path.string());
    std::string line;
    require(static_cast<bool>(std::getline(input, line)), "Missing matcher output row: " + path.string());
    const auto fields = split_tsv(line);
    require(fields.size() >= 4 && fields[0] == query_id && fields[1] == target_id,
            "Matcher output IDs do not match the requested pair: " + path.string());
    const auto count = parse_size(fields[2], "match count");
    require(count <= (fields.size() - 4) / 2 &&
            fields.size() == 4 + 2 * count,
            "Malformed matcher output row: " + path.string());
    match_ms = parse_double(fields[3], "match time");

    std::vector<image_search::PointMatch> matches;
    matches.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        const auto query_index = parse_size(fields[4 + 2 * i], "query point index");
        const auto target_index = parse_size(fields[5 + 2 * i], "target point index");
        require(query_index < query.keypoints.size() && target_index < target.keypoints.size(),
                "Matcher output contains an out-of-range keypoint index");
        matches.push_back({
            query.keypoints[query_index].pt,
            target.keypoints[target_index].pt,
            query_index,
            target_index
        });
    }
    require(!std::getline(input, line), "Matcher output contains duplicate or extra rows: " + path.string());
    return matches;
}

// Projects a point with a homography. Returns nullopt if the projected point is invalid.
std::optional<cv::Point2d> project(const cv::Matx33d& H, const cv::Point2d& point) {
    const cv::Vec3d projected = H * cv::Vec3d(point.x, point.y, 1.0);
    if (!std::isfinite(projected[0]) || !std::isfinite(projected[1]) ||
        !std::isfinite(projected[2]) || std::abs(projected[2]) <= 1e-12) {
        return std::nullopt;
    }
    const cv::Point2d result(projected[0] / projected[2], projected[1] / projected[2]);
    if (!std::isfinite(result.x) || !std::isfinite(result.y)) return std::nullopt;
    return result;
}

void write_number(std::ostream& output, double value) {
    output << std::setprecision(9) << value;
}

struct Evaluation {
    std::size_t matches = 0;
    std::size_t gt_matches = 0;          // measured against H^GT not the estimated H
    image_search::RansacResult verification;
    std::optional<double> corner_error;
    double match_ms = 0.0;
    double ransac_ms = 0.0;
};

// gt_matches: matches whose query point projected with H^GT is within tau of the
// target point. Then RANSAC on the same matches; corner_px only if H is valid.
Evaluation evaluate_pair(const std::vector<image_search::PointMatch>& matches,
                         double match_ms, const cv::Matx33d& ground_truth,
                         cv::Size query_size, const Options& options) {
    Evaluation result;
    result.matches = matches.size();
    result.match_ms = match_ms;
    for (const auto& match : matches) {
        const auto projected = project(ground_truth, match.query);
        if (projected && cv::norm(*projected - match.candidate) < options.tau) {
            ++result.gt_matches;
        }
    }
    const auto start = std::chrono::steady_clock::now();
    result.verification = image_search::run_ransac(
        matches, options.tau, options.max_iterations, options.confidence,
        options.adaptive, options.seed);
    result.ransac_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
    if (result.verification.success) {
        result.corner_error = image_search::evaluate_homography(
            result.verification.H, result.verification.inliers_count,
            ground_truth, query_size);
    }
    return result;
}


void write_result(const fs::path& path, const std::string& query_id,
                  const std::string& target_id, const Evaluation& result) {
    std::ofstream output(path);
    require(output.is_open(), "Cannot create " + path.string());
    const bool valid = result.verification.success;
    const auto inliers = valid ? result.verification.inliers_count : 0;
    output << query_id << '\t' << target_id << '\t' << result.matches << '\t'
           << result.gt_matches << '\t';
    if (result.matches == 0) output << "NA\tNA";
    else {
        write_number(output, static_cast<double>(result.gt_matches) / result.matches);
    }
    output << '\t' << inliers << '\t';
    if (result.matches == 0 || !valid) output << "NA";
    else write_number(output, static_cast<double>(inliers) / result.matches);
    output << '\t' << (valid ? 1 : 0) << '\t';
    if (result.corner_error) write_number(output, *result.corner_error);
    else output << "NA";
    output << '\t' << (result.corner_error && *result.corner_error < 5.0 ? 1 : 0) << '\t';
    write_number(output, result.match_ms);
    output << '\t';
    write_number(output, result.ransac_ms);
    output << '\n';
    require(static_cast<bool>(output), "Failed writing " + path.string());
}

// returns mean fraction of matches that are ground-truth or inliers, or nullopt
std::optional<double> mean_fraction(const Evaluation& result, bool ground_truth) {
    if (result.matches == 0 || (!ground_truth && !result.verification.success)) return std::nullopt;
    return static_cast<double>(ground_truth ? result.gt_matches :
        static_cast<std::size_t>(result.verification.inliers_count)) / result.matches;
}

// One pair summary row. This runner reports a single pair per matcher, so
// the means are the pairs values and success_rate is 0/1 here 
void write_summary_row(std::ostream& output, const std::string& split,
                       const std::string& matcher, const Evaluation& result) {
    output << split << '\t' << matcher << '\t';
    const auto gt_fraction = mean_fraction(result, true);
    const auto estimated_fraction = mean_fraction(result, false);
    if (gt_fraction) write_number(output, *gt_fraction);
    else output << "NA";
    output << '\t';
    if (estimated_fraction) write_number(output, *estimated_fraction);
    else output << "NA";
    output << '\t';
    if (result.corner_error) write_number(output, *result.corner_error);
    else output << "NA";
    output << '\t' << (result.corner_error && *result.corner_error < 5.0 ? 1.0 : 0.0) << '\n';
}

} // namespace

int main(int argc, char** argv) try {
    const Options options = parse_options(argc, argv);
    image_search::Dataset dataset(options.hpatches, options.split);
    // Fixed mode runs on validation sequences only (I1..I6 present).
    const auto validation = dataset.with_type(image_search::DatasetType::Validation);
    const auto sequence = std::find_if(validation.begin(), validation.end(),
        [&](const auto* item) { return item->name == options.sequence; });
    require(sequence != validation.end(), "Sequence is not in the validation split: " + options.sequence);
    require((*sequence)->images.size() == 6, "Expected six images in the HPatches sequence");

    const auto query_path = (*sequence)->images[0];
    const auto target_path = (*sequence)->images[static_cast<std::size_t>(options.target - 1)];
    const std::string query_id = options.sequence + "/1";
    const std::string target_id = options.sequence + "/" + std::to_string(options.target);
    const auto query_image = image_search::load_image(query_path);
    const auto target_image = image_search::load_image(target_path);
    // Same S=500 cap as prepare default so both matchers see identical points.
    const auto extracted_query = image_search::extract_rootsift_features(query_image, 500);
    const auto extracted_target = image_search::extract_rootsift_features(target_image, 500);

    // write this pairs cache so neural.py reads the exact same keypoints, then read it back
    fs::create_directories(options.output);
    image_search::LocalFeatureWriter cache_writer(options.output);
    cache_writer.append_image(query_id, query_path, query_image.size(), extracted_query);
    cache_writer.append_image(target_id, target_path, target_image.size(), extracted_target);
    cache_writer.finish();
    image_search::LocalFeatureReader feature_cache(options.output);
    const auto query = feature_cache.load_features(query_id);
    const auto target = feature_cache.load_features(target_id);

    // pairs.tsv: rank = j-1 for target I_j
    const auto pairs_path = options.output / "pairs.tsv";
    {
        std::ofstream pairs(pairs_path);
        require(pairs.is_open(), "Cannot create pairs.tsv");
        pairs << query_id << '\t' << target_id << '\t' << options.target - 1 << '\n';
        require(static_cast<bool>(pairs), "Failed writing pairs.tsv");
    }

    double classic_ms = 0.0;
    std::vector<image_search::PointMatch> classic_matches;
    const auto classic_start = std::chrono::steady_clock::now();
    classic_matches = image_search::match_sift(query, target, options.rho);
    classic_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - classic_start).count();
    {
        std::ofstream output(options.output / "classic.tsv");
        require(output.is_open(), "Cannot create classic.tsv");
        output << query_id << '\t' << target_id << '\t' << classic_matches.size() << '\t';
        write_number(output, classic_ms);
        for (const auto& match : classic_matches) {
            output << '\t' << match.query_index << '\t' << match.candidate_index;
        }
        output << '\n';
        require(static_cast<bool>(output), "Failed writing classic.tsv");
    }

    //read the lightglue matches from neural.py which uses the same cache and pair as above
    const fs::path script = fs::path(IMAGE_SEARCH_SOURCE_DIR) / "neural.py";
    std::vector<std::string> python_args{
        "python3", script.string(), "lightglue",
        "--cache", options.output.string(),
        "--device", options.device,
        "--pairs", pairs_path.string(),
        "--out", (options.output / "lg.tsv").string()
    };
    if (!options.lightglue_path.empty()) {
        python_args.push_back("--lightglue-path");
        python_args.push_back(options.lightglue_path.string());
    }
    run_python(python_args);

    double lightglue_ms = 0.0;
    const auto lightglue_matches = read_match_row(
        options.output / "lg.tsv", query_id, target_id, query, target, lightglue_ms);
    // HPatches stores the GT homography next to the images as H_1_j.
    const auto ground_truth = image_search::read_ground_truth_homography(
        ((*sequence)->images[0].parent_path() /
         ("H_1_" + std::to_string(options.target))).c_str());
    require(ground_truth.has_value(), "Cannot read ground-truth homography for " + target_id);

    const auto classic_evaluation = evaluate_pair(
        classic_matches, classic_ms, *ground_truth, query_image.size(), options);
    const auto lightglue_evaluation = evaluate_pair(
        lightglue_matches, lightglue_ms, *ground_truth, query_image.size(), options);
    write_result(options.output / "results-classic.tsv", query_id, target_id, classic_evaluation);
    write_result(options.output / "results-lg.tsv", query_id, target_id, lightglue_evaluation);
    {
        std::ofstream summary(options.output / "summary-fixed.tsv", std::ios::trunc);
        require(summary.is_open(), "Cannot create summary-fixed.tsv");
        write_summary_row(summary, "validation", "classic", classic_evaluation);
        write_summary_row(summary, "validation", "lightglue", lightglue_evaluation);
        require(static_cast<bool>(summary), "Failed writing summary-fixed.tsv");
    }

    std::cout << "Completed " << query_id << " -> " << target_id << '\n'
              << "RootSIFT features: " << query.keypoints.size() << " / "
              << target.keypoints.size() << '\n'
              << "Classic matches / final inliers: " << classic_matches.size() << " / "
              << classic_evaluation.verification.inliers_count << '\n'
              << "LightGlue matches / final inliers: " << lightglue_matches.size() << " / "
              << lightglue_evaluation.verification.inliers_count << '\n'
              << "Results: " << options.output << '\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr << "Error: " << error.what() << '\n';
    return 1;
}
