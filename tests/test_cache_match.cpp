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
    const std::vector<std::array<float, 128>>& descriptors) {
    image_search::SiftFeatures features;
    features.descriptors = cv::Mat(
        static_cast<int>(descriptors.size()), 128, CV_32F, cv::Scalar(0));
    for (std::size_t i = 0; i < descriptors.size(); ++i) {
        features.keypoints.emplace_back(
            static_cast<float>(i * 10), 20.0f, 5.0f, 0.0f);
        std::copy(descriptors[i].begin(), descriptors[i].end(),
                  features.descriptors.ptr<float>(static_cast<int>(i)));
    }
    return features;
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

        std::array<float, 128> query_descriptor{};
        query_descriptor[0] = 1.0f;
        std::array<float, 128> second_descriptor{};
        second_descriptor[1] = 1.0f;
        const auto query = make_features({query_descriptor});
        const auto target = make_features({query_descriptor, second_descriptor});
        const auto empty = make_features({});
        {
            image_search::LocalFeatureWriter writer(cache);
            writer.append_image("v_bird/1", "v_bird/1.ppm",
                                cv::Size(100, 100), query);
            writer.append_image("v_bird/2", "v_bird/2.ppm",
                                cv::Size(100, 100), target);
            writer.append_image("v_bird/3", "v_bird/3.ppm",
                                cv::Size(100, 100), empty);
            writer.append_image("v_bird/4", "v_bird/4.ppm",
                                cv::Size(100, 100), empty);
            writer.append_image("v_bird/5", "v_bird/5.ppm",
                                cv::Size(100, 100), empty);
            writer.append_image("v_bird/6", "v_bird/6.ppm",
                                cv::Size(100, 100), empty);
            writer.finish();
        }

        const auto pairs = temporary / "pairs.tsv";
        {
            std::ofstream file(pairs);
            file << "v_bird/1\tv_bird/2\t0\n"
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
            {"v_bird/1", "v_bird/2"},
            {"v_bird/1", "v_bird/3"},
            {"v_bird/3", "v_bird/2"}
        };
        validate_outputs(output, explicit_pairs, {1, 0, 0});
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

        check(setenv("CACHE_MATCH_TEST_INVALID", "0", 1) == 0,
              "Could not disable invalid-output test case");
        const auto hpatches = temporary / "hpatches";
        const auto sequence = hpatches / "v_bird";
        fs::create_directories(sequence);
        for (int image = 1; image <= 6; ++image) {
            std::ofstream(sequence / (std::to_string(image) + ".ppm"));
        }
        const auto split = temporary / "split.txt";
        {
            std::ofstream file(split);
            file << "v_bird validation\n";
            check(static_cast<bool>(file), "Could not write fixed-mode split");
        }
        const auto fixed_output = temporary / "fixed-output";
        check(run_matcher(argv[1], {
                  "-cache", cache.string(), "-hp", hpatches.string(),
                  "-split", split.string(), "-set", "validation",
                  "-out", fixed_output.string(), "-device", "cpu"
              }),
              "Fixed mode failed to generate and validate split pairs");
        const std::vector<std::pair<std::string, std::string>> fixed_pairs{
            {"v_bird/1", "v_bird/2"},
            {"v_bird/1", "v_bird/3"},
            {"v_bird/1", "v_bird/4"},
            {"v_bird/1", "v_bird/5"},
            {"v_bird/1", "v_bird/6"}
        };
        validate_outputs(fixed_output, fixed_pairs, {1, 0, 0, 0, 0});
        std::ifstream generated_pairs(fixed_output / "pairs.tsv");
        std::string pair_line;
        for (std::size_t index = 0; index < fixed_pairs.size(); ++index) {
            check(static_cast<bool>(std::getline(generated_pairs, pair_line)),
                  "Fixed mode did not generate all five pairs");
            const auto fields = split_tsv(pair_line);
            check(fields.size() == 3 &&
                      fields[0] == fixed_pairs[index].first &&
                      fields[1] == fixed_pairs[index].second &&
                      fields[2] == std::to_string(index + 1),
                  "Fixed mode generated an invalid pair contract");
        }
        check(!std::getline(generated_pairs, pair_line),
              "Fixed mode generated unexpected extra pairs");
        marker_file.close();
        marker_file.open(marker);
        calls.clear();
        marker_file >> calls;
        check(calls == "xxx", "Fixed-mode batch must invoke Python once");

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