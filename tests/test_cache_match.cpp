#include "image_search/local_feature_writer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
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

void check(bool condition, const std::string& message) {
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

image_search::SiftFeatures make_features(
    const std::vector<std::array<float, 128>>& descriptors,
    const std::vector<cv::Point2f>& points) {
    check(descriptors.size() == points.size(),
          "Feature fixture has mismatched descriptors and points");
    image_search::SiftFeatures features;
    features.descriptors = cv::Mat(
        static_cast<int>(descriptors.size()), 128, CV_32F, cv::Scalar(0));
    for (std::size_t i = 0; i < descriptors.size(); ++i) {
        features.keypoints.emplace_back(points[i], 5.0f, 0.0f);
        std::copy(descriptors[i].begin(), descriptors[i].end(),
                  features.descriptors.ptr<float>(static_cast<int>(i)));
    }
    return features;
}

std::array<float, 128> descriptor(std::size_t index) {
    std::array<float, 128> values{};
    values[index] = 1.0f;
    return values;
}

class EnvironmentValue {
public:
    explicit EnvironmentValue(const char* name) : name_(name) {
        if (const char* value = std::getenv(name)) {
            previous_ = value;
        }
    }

    ~EnvironmentValue() {
        if (previous_) {
            setenv(name_.c_str(), previous_->c_str(), 1);
        } else {
            unsetenv(name_.c_str());
        }
    }

private:
    std::string name_;
    std::optional<std::string> previous_;
};

void validate_outputs(
    const fs::path& output,
    const std::vector<std::pair<std::string, std::string>>& expected,
    const std::vector<std::size_t>& expected_counts) {
    check(expected.size() == expected_counts.size(),
          "Invalid test expectations");
    for (const std::string filename : {"classic.tsv", "lg.tsv"}) {
        std::ifstream input(output / filename);
        check(input.is_open(), "Missing " + filename);
        std::string line;
        for (std::size_t row = 0; row < expected.size(); ++row) {
            check(static_cast<bool>(std::getline(input, line)),
                  "Missing output row in " + filename);
            const auto fields = split_tsv(line);
            check(fields.size() >= 4 &&
                      fields[0] == expected[row].first &&
                      fields[1] == expected[row].second,
                  "Unexpected output IDs or row order in " + filename);
            const auto count = static_cast<std::size_t>(std::stoull(fields[2]));
            check(fields.size() == 4 + 2 * count,
                  "Output K and index fields disagree in " + filename);
            const double elapsed = std::stod(fields[3]);
            check(std::isfinite(elapsed) && elapsed >= 0.0,
                  "Invalid output time in " + filename);
            check(count == expected_counts[row],
                  "Unexpected number of matches in " + filename);
            if (count == 1) {
                check(fields[4] == "0" && fields[5] == "0",
                      "Expected the known one-feature match");
            }
        }
        check(!std::getline(input, line), "Unexpected extra row in " + filename);
    }
}

void validate_geometry_outputs(
    const fs::path& output,
    const std::vector<std::pair<std::string, std::string>>& expected,
    const std::vector<bool>& expected_success) {
    check(expected.size() == expected_success.size(),
          "Invalid geometry test expectations");
    for (const std::string filename : {"ransac-classic.tsv", "ransac-lg.tsv"}) {
        std::ifstream input(output / filename);
        check(input.is_open(), "Missing " + filename);
        std::string line;
        for (std::size_t row = 0; row < expected.size(); ++row) {
            check(static_cast<bool>(std::getline(input, line)),
                  "Missing RANSAC output row in " + filename);
            const auto fields = split_tsv(line);
            check(fields.size() == 16 &&
                      fields[0] == expected[row].first &&
                      fields[1] == expected[row].second,
                  "Unexpected RANSAC row IDs or field count in " + filename);
            const bool success = fields[2] == "1";
            check((success || fields[2] == "0") &&
                      success == expected_success[row],
                  "Unexpected RANSAC success state in " + filename);
            const auto inliers = static_cast<std::size_t>(std::stoull(fields[3]));
            const double match_ms = std::stod(fields[5]);
            const double ransac_ms = std::stod(fields[6]);
            check(std::isfinite(match_ms) && match_ms >= 0.0 &&
                      std::isfinite(ransac_ms) && ransac_ms >= 0.0,
                  "Matcher and RANSAC times must be finite and nonnegative");
            if (success) {
                check(inliers >= 4, "Successful RANSAC needs at least four inliers");
                const double median = std::stod(fields[4]);
                check(std::isfinite(median) && median >= 0.0 && median < 3.0,
                      "Successful RANSAC must report its final median error");
                std::array<double, 9> homography{};
                for (std::size_t i = 0; i < homography.size(); ++i) {
                    homography[i] = std::stod(fields[7 + i]);
                    check(std::isfinite(homography[i]),
                          "Successful RANSAC must report a finite homography");
                }
                const double denominator = homography[6] * 10.0 +
                                           homography[7] * 10.0 +
                                           homography[8];
                const double projected_x = (homography[0] * 10.0 +
                                            homography[1] * 10.0 +
                                            homography[2]) / denominator;
                const double projected_y = (homography[3] * 10.0 +
                                            homography[4] * 10.0 +
                                            homography[5]) / denominator;
                check(std::hypot(projected_x - 22.0, projected_y - 3.0) < 1e-3,
                      "Estimated homography does not map the synthetic inlier");
                check(inliers == 6,
                      "Synthetic outliers must not be counted as inliers");
            } else {
                check(inliers == 0 && fields[4] == "NA",
                      "Failed RANSAC must have zero inliers and NA median error");
                for (std::size_t i = 7; i < fields.size(); ++i) {
                    check(fields[i] == "NA",
                          "Failed RANSAC must not report an estimated homography");
                }
            }
        }
        check(!std::getline(input, line), "Unexpected extra RANSAC row in " + filename);
    }
}

struct ExpectedRankingRow {
    std::string query_id;
    std::string target_id;
    int initial_rank;
    int after_rank;
    bool success;
    int inliers;
};

void validate_reranked_outputs(
    const fs::path& output,
    const std::vector<ExpectedRankingRow>& expected) {
    for (const std::string filename : {
             "reranked-classic.tsv", "reranked-lg.tsv"}) {
        std::ifstream input(output / filename);
        check(input.is_open(), "Missing " + filename);
        std::string line;
        for (const auto& row : expected) {
            check(static_cast<bool>(std::getline(input, line)),
                  "Missing reranked row in " + filename);
            const auto fields = split_tsv(line);
            check(fields.size() == 7 &&
                      fields[0] == row.query_id &&
                      fields[1] == row.target_id &&
                      std::stoi(fields[2]) == row.initial_rank &&
                      std::stoi(fields[3]) == row.after_rank,
                  "Reranked order or original rank is incorrect in " + filename);
            check(fields[4] == (row.success ? "1" : "0") &&
                      std::stoi(fields[5]) == row.inliers,
                  "Reranked geometry fields are incorrect in " + filename);
            if (row.success) {
                check(std::isfinite(std::stod(fields[6])),
                      "Valid candidate must retain its median error");
            } else {
                check(fields[6] == "NA",
                      "Invalid candidate must have an undefined median error");
            }
        }
        check(!std::getline(input, line),
              "Reranked output contains an extra or duplicate target in " +
                  filename);
    }
}

bool run_matcher(const fs::path& executable,
                 std::vector<std::string> options) {
    std::vector<std::string> arguments{executable.string()};
    arguments.insert(arguments.end(), options.begin(), options.end());
    std::vector<char*> argv;
    argv.reserve(arguments.size() + 1);
    for (auto& argument : arguments) {
        argv.push_back(argument.data());
    }
    argv.push_back(nullptr);

    pid_t process = -1;
    const int spawn_error =
        posix_spawn(&process, executable.c_str(), nullptr, nullptr, argv.data(), environ);
    check(spawn_error == 0, "Could not launch match_cache executable");
    int status = 0;
    check(waitpid(process, &status, 0) == process,
          "Could not wait for match_cache");
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

}  // namespace

int main(int argc, char** argv) {
    fs::path temporary;
    try {
        check(argc == 2, "Usage: test_cache_match <match_cache executable>");
        temporary = fs::temp_directory_path() /
                    ("test_cache_match_" +
                     std::to_string(static_cast<long long>(getpid())));
        const auto cache = temporary / "cache";
        const auto output = temporary / "output";
        const auto bin = temporary / "bin";
        fs::create_directories(cache);
        fs::create_directories(bin);

        std::vector<std::array<float, 128>> descriptors;
        for (std::size_t i = 0; i < 8; ++i) {
            descriptors.push_back(descriptor(i));
        }
        const std::vector<cv::Point2f> query_points{
            {10, 10}, {90, 10}, {90, 90}, {10, 90},
            {50, 30}, {25, 70}, {30, 40}, {70, 80}
        };
        std::vector<cv::Point2f> target_points;
        for (std::size_t i = 0; i < 6; ++i) {
            target_points.emplace_back(query_points[i].x + 12.0f,
                                       query_points[i].y - 7.0f);
        }
        target_points.emplace_back(220.0f, 20.0f);
        target_points.emplace_back(10.0f, 220.0f);
        const auto query = make_features(descriptors, query_points);
        const auto target = make_features(descriptors, target_points);
        const auto empty = make_features({}, {});
        const std::vector<std::array<float, 128>> fewer_descriptors{
            descriptors[0], descriptors[1], descriptors[2]
        };
        const std::vector<cv::Point2f> fewer_points{
            {22, 3}, {102, 3}, {102, 83}
        };
        const auto fewer = make_features(fewer_descriptors, fewer_points);
        const std::vector<std::array<float, 128>> degenerate_descriptors{
            descriptors[0], descriptors[1], descriptors[2], descriptors[3]
        };
        const std::vector<cv::Point2f> collinear_points{
            {0, 0}, {10, 10}, {20, 20}, {30, 30}
        };
        const auto degenerate = make_features(degenerate_descriptors, collinear_points);
        std::vector<std::string> fixed_sequences{"v_bird"};
        for (int sequence = 0; sequence < 22; ++sequence) {
            fixed_sequences.push_back("v_fixed_" + std::to_string(sequence));
        }
        {
            image_search::LocalFeatureWriter writer(cache);
            writer.append_image("v_bird/1", "v_bird/1.ppm",
                                cv::Size(100, 100), query);
            writer.append_image("v_bird/2", "v_bird/2.ppm",
                                cv::Size(100, 100), target);
            writer.append_image("v_bird/3", "v_bird/3.ppm",
                                cv::Size(100, 100), empty);
            writer.append_image("v_bird/4", "v_bird/4.ppm",
                                cv::Size(100, 100), fewer);
            writer.append_image("v_bird/5", "v_bird/5.ppm",
                                cv::Size(100, 100), degenerate);
            writer.append_image("v_bird/6", "v_bird/6.ppm",
                                cv::Size(100, 100), empty);
            writer.append_image("i_empty/1", "i_empty/1.ppm", cv::Size(100, 100), empty);
            writer.append_image("i_empty/2", "i_empty/2.ppm", cv::Size(100, 100), empty);
            for (const auto& name : fixed_sequences) {
                if (name == "v_bird") continue;
                writer.append_image(name + "/1", name + "/1.ppm",
                                    cv::Size(100, 100), query);
                writer.append_image(name + "/2", name + "/2.ppm",
                                    cv::Size(100, 100), target);
                writer.append_image(name + "/3", name + "/3.ppm",
                                    cv::Size(100, 100), empty);
                writer.append_image(name + "/4", name + "/4.ppm",
                                    cv::Size(100, 100), fewer);
                writer.append_image(name + "/5", name + "/5.ppm",
                                    cv::Size(100, 100), degenerate);
                writer.append_image(name + "/6", name + "/6.ppm",
                                    cv::Size(100, 100), empty);
            }
            writer.finish();
        }

        const auto pairs = temporary / "pairs.tsv";
        {
            std::ofstream file(pairs);
            file << "v_bird/1\tv_bird/5\t4\n"
                 << "v_bird/1\tv_bird/2\t0\n"
                 << "v_bird/1\tv_bird/6\t5\n"
                 << "v_bird/1\tv_bird/4\t3\n"
                 << "v_bird/1\tv_bird/3\t1\n"
                 << "v_bird/3\tv_bird/2\t2\n";
            check(static_cast<bool>(file), "Could not write test pairs.tsv");
        }

        const auto marker = temporary / "python-called";
        const auto fake_python = bin / "python3";
        {
            std::ofstream script(fake_python);
            script << "#!/bin/sh\n"
                   << "printf x >> \"$CACHE_MATCH_TEST_MARKER\"\n"
                   << "while [ \"$#\" -gt 0 ]; do\n"
                   << "  if [ \"$1\" = \"--out\" ]; then\n"
                   << "    if [ \"${CACHE_MATCH_TEST_INVALID:-0}\" = \"1\" ]; then\n"
                   << "      printf 'wrong\\tpair\\t0\\t0\\n' > \"$2\"\n"
                   << "      exit 0\n"
                   << "    fi\n"
                   << "    cp \"$(dirname \"$2\")/classic.tsv\" \"$2\"\n"
                   << "    exit $?\n"
                   << "  fi\n"
                   << "  shift\n"
                   << "done\n"
                   << "exit 2\n";
            check(static_cast<bool>(script), "Could not write Python test stub");
        }
        fs::permissions(fake_python, fs::perms::owner_exec |
                                         fs::perms::owner_read |
                                         fs::perms::owner_write);

        const EnvironmentValue old_path("PATH");
        const EnvironmentValue old_marker("CACHE_MATCH_TEST_MARKER");
        const EnvironmentValue old_invalid("CACHE_MATCH_TEST_INVALID");
        const char* current_path = std::getenv("PATH");
        const std::string path = bin.string() + ":" +
                                 (current_path ? current_path : "");
        check(setenv("PATH", path.c_str(), 1) == 0,
              "Could not set PATH for test stub");
        check(setenv("CACHE_MATCH_TEST_MARKER", marker.c_str(), 1) == 0,
              "Could not set Python test marker");

        check(run_matcher(argv[1], {
                  "-cache", cache.string(), "-pairs", pairs.string(),
                  "-out", output.string(), "-device", "cpu"
              }),
              "match_cache failed its batch validation");
        const std::vector<std::pair<std::string, std::string>> explicit_pairs{
            {"v_bird/1", "v_bird/5"},
            {"v_bird/1", "v_bird/2"},
            {"v_bird/1", "v_bird/6"},
            {"v_bird/1", "v_bird/4"},
            {"v_bird/1", "v_bird/3"},
            {"v_bird/3", "v_bird/2"}
        };
        validate_outputs(output, explicit_pairs, {4, 8, 0, 3, 0, 0});
        validate_geometry_outputs(
            output, explicit_pairs, {false, true, false, false, false, false});
        validate_reranked_outputs(output, {
            {"v_bird/1", "v_bird/2", 0, 1, true, 6},
            {"v_bird/1", "v_bird/3", 1, 2, false, 0},
            {"v_bird/1", "v_bird/4", 3, 3, false, 0},
            {"v_bird/1", "v_bird/5", 4, 4, false, 0},
            {"v_bird/1", "v_bird/6", 5, 5, false, 0},
            {"v_bird/3", "v_bird/2", 2, 1, false, 0}
        });
        std::ifstream marker_file(marker);
        std::string calls;
        marker_file >> calls;
        check(calls == "x", "neural.py must be invoked exactly once");

        check(setenv("CACHE_MATCH_TEST_INVALID", "1", 1) == 0,
              "Could not enable invalid-output test case");
        check(!run_matcher(argv[1], {
                  "-cache", cache.string(), "-pairs", pairs.string(),
                  "-out", (temporary / "invalid-output").string(), "-device", "cpu"
              }),
              "Mismatched LightGlue output IDs were accepted");
        marker_file.close();
        marker_file.open(marker);
        calls.clear();
        marker_file >> calls;
        check(calls == "xx", "Each batch run must invoke Python exactly once");

        for (const std::string rho : {"0", "1", "nan"}) {
            check(!run_matcher(argv[1], {
                      "-cache", cache.string(), "-pairs", pairs.string(),
                      "-out", (temporary / ("invalid-rho-" + rho)).string(),
                      "-rho", rho, "-device", "cpu"
                  }),
                  "match_cache accepted an invalid Lowe ratio");
        }

        check(setenv("CACHE_MATCH_TEST_INVALID", "0", 1) == 0,
              "Could not disable invalid-output test case");
        const auto hpatches = temporary / "hpatches";
        const auto split = temporary / "split.txt";
        {
            std::ofstream file(split);
            for (const auto& name : fixed_sequences) {
                const auto sequence = hpatches / name;
                fs::create_directories(sequence);
                for (int image = 1; image <= 6; ++image) {
                    std::ofstream(sequence / (std::to_string(image) + ".ppm"));
                }
                for (int target_view = 2; target_view <= 6; ++target_view) {
                    std::ofstream homography(sequence /
                                             ("H_1_" + std::to_string(target_view)));
                    homography << "1 0 12\n0 1 -7\n0 0 1\n";
                    check(static_cast<bool>(homography),
                          "Could not write fixed ground-truth homography");
                }
                file << name << " validation\n";
            }
            check(static_cast<bool>(file), "Could not write fixed-mode split");
        }
        const auto fixed_output = temporary / "fixed-output";
        check(run_matcher(argv[1], {
                  "-cache", cache.string(), "-hp", hpatches.string(),
                  "-split", split.string(), "-set", "validation",
                  "-out", fixed_output.string(), "-device", "cpu"
              }),
              "Fixed mode failed to evaluate the complete 115-pair split");
        std::vector<std::pair<std::string, std::string>> fixed_pairs;
        std::vector<std::size_t> fixed_match_counts;
        std::vector<bool> fixed_ransac_success;
        for (const auto& name : fixed_sequences) {
            for (int target_view = 2; target_view <= 6; ++target_view) {
                fixed_pairs.emplace_back(
                    name + "/1", name + "/" + std::to_string(target_view));
                fixed_match_counts.push_back(
                    target_view == 2 ? 8 : (target_view == 3 || target_view == 6 ? 0 :
                                            target_view == 4 ? 3 : 4));
                fixed_ransac_success.push_back(target_view == 2);
            }
        }
        check(fixed_pairs.size() == 115, "Test fixture must include 115 fixed pairs");
        validate_outputs(fixed_output, fixed_pairs, fixed_match_counts);
        validate_geometry_outputs(fixed_output, fixed_pairs, fixed_ransac_success);
        check(!fs::exists(fixed_output / "reranked-classic.tsv") &&
                  !fs::exists(fixed_output / "reranked-lg.tsv"),
              "Fixed mode must skip reranking");
        std::ifstream generated_pairs(fixed_output / "pairs.tsv");
        std::string pair_line;
        for (std::size_t index = 0; index < fixed_pairs.size(); ++index) {
            check(static_cast<bool>(std::getline(generated_pairs, pair_line)),
                  "Fixed mode did not generate all five pairs");
            const auto fields = split_tsv(pair_line);
            check(fields.size() == 3 &&
                      fields[0] == fixed_pairs[index].first &&
                      fields[1] == fixed_pairs[index].second &&
                      fields[2] == std::to_string(index % 5 + 1),
                  "Fixed mode generated an invalid pair contract");
        }
        check(!std::getline(generated_pairs, pair_line),
              "Fixed mode generated unexpected extra pairs");
        marker_file.close();
        marker_file.open(marker);
        calls.clear();
        marker_file >> calls;
        check(calls == "xxx", "Fixed-mode batch must invoke Python once");

        const auto retrieval_pairs = temporary / "retrieval-pairs.tsv";
        const auto retrieval_metrics = temporary / "retrieval.tsv";
        const auto metrics_output = temporary / "metrics-output";
        {
            std::ofstream file(retrieval_pairs);
            file << "v_bird/1\ti_empty/2\t1\nv_bird/1\tv_bird/2\t2\n";
            std::ofstream initial(retrieval_metrics);
            initial << "v_bird/1\t2\t0.2\t1\t0.2\t0.2\t0.1\t2\n"
                    << "i_empty/1\t0\t0\t0\t0\t0\t0\t3\n";
        }
        check(run_matcher(argv[1], {
                  "-cache", cache.string(), "-pairs", retrieval_pairs.string(),
                  "-retrieval-tsv", retrieval_metrics.string(), "-C", "10",
                  "-out", metrics_output.string(), "-device", "cpu"
              }), "Could not compute final retrieval metrics");
        std::ifstream measured(metrics_output / "queries.tsv");
        for (const std::string query_id : {"v_bird/1", "i_empty/1"}) {
            const bool has_hits = query_id == "v_bird/1";
            for (const std::string matcher : {"classic", "lg"}) {
                std::string line;
                check(static_cast<bool>(std::getline(measured, line)), "Missing query metrics row");
                const auto fields = split_tsv(line);
                check(fields.size() == 16 && fields[0] == query_id && fields[1] == matcher &&
                          fields[2] == (has_hits ? "2" : "0"), "Invalid queries.tsv schema or IDs");
                check(std::stod(fields[3]) == (has_hits ? 0.2 : 0.0) &&
                          std::stod(fields[4]) == (has_hits ? 1.0 : 0.0) &&
                          std::stod(fields[5]) == (has_hits ? 0.2 : 0.0) &&
                          std::stod(fields[6]) == (has_hits ? 0.2 : 0.0) &&
                          std::stod(fields[7]) == (has_hits ? 0.1 : 0.0) &&
                          fields[15] == "1",
                      "Initial retrieval metrics or below-C flag are incorrect");
                check(std::stod(fields[7]) == (has_hits ? 0.1 : 0.0) &&
                          std::stod(fields[8]) == (has_hits ? 0.2 : 0.0) &&
                          std::stod(fields[9]) == (has_hits ? 0.2 : 0.0) &&
                          std::stod(fields[10]) == (has_hits ? 0.2 : 0.0),
                      "Reranked retrieval metrics are incorrect");
                const double search_ms = std::stod(fields[11]);
                const double match_ms = std::stod(fields[12]);
                const double verify_ms = std::stod(fields[13]);
                check(search_ms == (has_hits ? 2 : 3) && match_ms >= 0.0 &&
                          (has_hits ? verify_ms > 0.0 : (match_ms == 0.0 && verify_ms == 0.0)) &&
                          std::stod(fields[14]) == search_ms + match_ms + verify_ms,
                      "Query stage times are incorrect");
            }
        }
        check(measured.peek() == EOF, "Unexpected extra query rows");
        check(fs::file_size(metrics_output / "summary-retrieval.csv") > 0, "Missing retrieval summary");

        const auto empty_pairs = temporary / "empty-pairs.tsv";
        const auto empty_metrics = temporary / "empty-retrieval.tsv";
        {
            std::ofstream file(empty_pairs);
            std::ofstream initial(empty_metrics);
            initial << "i_empty/1\t0\t0\t0\t0\t0\t0\t3\n";
        }
        const auto empty_output = temporary / "empty-output";
        check(run_matcher(argv[1], {
                  "-cache", cache.string(), "-pairs", empty_pairs.string(),
                  "-retrieval-tsv", empty_metrics.string(), "-out", empty_output.string()
              }), "All-empty retrieval failed");
        check(fs::file_size(empty_output / "lg.tsv") == 0, "Empty retrieval has LightGlue matches");
        std::ifstream empty_queries(empty_output / "queries.tsv");
        std::string empty_line;
        for (const std::string matcher : {"classic", "lg"}) {
            check(static_cast<bool>(std::getline(empty_queries, empty_line)) &&
                      empty_line == "i_empty/1\t" + matcher + "\t0\t0\t0\t0\t0\t0\t0\t0\t0\t3\t0\t0\t3\t1",
                  "All-empty retrieval lost its query metrics");
        }
        check(empty_queries.peek() == EOF, "Unexpected extra rows in empty-run query metrics");

        fs::remove_all(temporary);
        std::cout << "test_cache_match: ALL PASSED\n";
        return 0;
    } catch (const std::exception& error) {
        if (!temporary.empty()) {
            std::error_code ignored;
            fs::remove_all(temporary, ignored);
        }
        std::cerr << "test_cache_match: FAIL: " << error.what() << '\n';
        return 1;
    }
}
