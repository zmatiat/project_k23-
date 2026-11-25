#include <array>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <map>
#include <regex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

// The assignment runs on Linux. Spawn verify directly with an argument vector,
// avoiding shell interpretation of dataset paths or other arguments.
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
extern char** environ;

namespace fs = std::filesystem;
namespace {

void check(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

struct TemporaryDirectory {
    fs::path path;
    TemporaryDirectory() {
        std::string pattern = (fs::temp_directory_path() / "k23_homography_metrics_XXXXXX").string();
        const char* created = ::mkdtemp(pattern.data());
        check(created != nullptr, "Cannot create temporary fixture directory");
        path = created;
    }
    ~TemporaryDirectory() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

std::string read_text(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    check(input.is_open(), "Cannot read " + path.string());
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

int run_process(std::vector<std::string> arguments, const fs::path& stdout_path,
                const fs::path& stderr_path) {
    std::vector<char*> argv;
    for (auto& argument : arguments) argv.push_back(argument.data());
    argv.push_back(nullptr);
    posix_spawn_file_actions_t actions;
    int error = posix_spawn_file_actions_init(&actions);
    check(error == 0, "Cannot initialize process file actions");
    error = posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO,
        stdout_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (!error) error = posix_spawn_file_actions_addopen(&actions, STDERR_FILENO,
        stderr_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    pid_t pid = -1;
    if (!error) error = posix_spawn(&pid, argv[0], &actions, nullptr, argv.data(), environ);
    posix_spawn_file_actions_destroy(&actions);
    check(error == 0, "Cannot start verify: " + std::string(std::strerror(error)));

    // A broken child process must not leave the test waiting indefinitely.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(90);
    int status = 0;
    while (true) {
        const pid_t finished = waitpid(pid, &status, WNOHANG);
        if (finished == pid) break;
        if (finished == -1 && errno != EINTR) throw std::runtime_error("waitpid failed");
        if (std::chrono::steady_clock::now() >= deadline) {
            kill(pid, SIGKILL);
            while (waitpid(pid, &status, 0) == -1 && errno == EINTR) {}
            throw std::runtime_error("verify exceeded the 90-second test timeout");
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

struct RunResult {
    std::string console;
    std::string errors;
    std::map<std::string, std::string> fields;
    std::vector<std::map<std::string, std::string>> queries;
};

void check_grouped_results(const RunResult& result, std::size_t candidate_limit) {
    const auto& fields = result.fields;
    const auto near = [](double actual, double expected, const std::string& name) {
        check(std::abs(actual - expected) <= 1e-5 * std::max(1.0, std::abs(expected)),
              "Wrong grouped result: " + name);
    };
    for (const std::string group : {"Illumination", "Viewpoint"}) {
        const std::string prefix = group + "-";
        std::vector<const std::map<std::string, std::string>*> queries;
        for (const auto& query : result.queries) {
            const bool illumination = query.at("Query").starts_with("i_");
            if (illumination == (group == "Illumination")) queries.push_back(&query);
        }
        check(std::stoul(fields.at(prefix + "QueryCount")) == queries.size(), "Wrong group query count");
        check(std::stoul(fields.at(prefix + "HomographyPairs")) == 5 * queries.size(), "Wrong group homography denominator");
        std::size_t short_queries = 0;
        for (const auto* query : queries) {
            if (std::stoul(query->at("Candidates")) < candidate_limit) ++short_queries;
        }
        check(std::stoul(fields.at(prefix + "QueriesWithFewerThanC")) == short_queries,
              "Wrong group short-list count");
        for (const std::string stage : {"Before", "Matches", "After"}) {
            for (const std::string metric : {"Recall@5", "Recall@10", "AP@10"}) {
                const std::string summary_metric = metric == "AP@10" ? "MAP@10" : metric;
                const std::string key = prefix + "Mean" + stage + summary_metric;
                if (queries.empty()) {
                    check(fields.at(key) == "NA", "Empty group mean must be NA");
                } else {
                    double sum = 0;
                    for (const auto* query : queries) sum += std::stod(query->at(stage + "-" + metric));
                    near(std::stod(fields.at(key)), sum / queries.size(), key);
                }
            }
        }
        if (queries.empty()) {
            check(fields.at(prefix + "AverageTotalTimeMs") == "NA", "Empty group time must be NA");
            check(fields.at(prefix + "ValidHomographyRate") == "NA", "Empty group rate must be NA");
            check(fields.at(prefix + "MeanCornerErrorPx") == "NA", "Empty group error must be NA");
        } else {
            const double candidate = std::stod(fields.at(prefix + "AverageCandidateTimeMs"));
            const double matching = std::stod(fields.at(prefix + "AverageMatchingTimeMs"));
            const double verification = std::stod(fields.at(prefix + "AverageVerificationTimeMs"));
            near(std::stod(fields.at(prefix + "AverageTotalTimeMs")), candidate + verification, "group time sum");
            check(matching <= verification + 1e-5, "Matching exceeds verification time");
        }
    }
    const double pairs = std::stod(fields.at("HomographyPairs"));
    double valid_pairs = 0, accurate_pairs = 0, error_sum = 0;
    for (const std::string group : {"Illumination", "Viewpoint"}) {
        const std::string prefix = group + "-";
        const double count = std::stod(fields.at(prefix + "HomographyPairs"));
        if (!count) continue;
        const double valid = std::round(std::stod(fields.at(prefix + "ValidHomographyRate")) * count);
        valid_pairs += valid;
        accurate_pairs += std::round(std::stod(fields.at(prefix + "AccurateHomographyRate5px")) * count);
        if (valid) error_sum += valid * std::stod(fields.at(prefix + "MeanCornerErrorPx"));
    }
    near(std::stod(fields.at("ValidHomographyRate")), valid_pairs / pairs, "global validity");
    near(std::stod(fields.at("AccurateHomographyRate5px")), accurate_pairs / pairs, "global accuracy");
    if (valid_pairs) near(std::stod(fields.at("MeanCornerErrorPx")), error_sum / valid_pairs, "global corner error");
    else check(fields.at("MeanCornerErrorPx") == "NA", "Failed global mean must be NA");

    for (const std::string time : {"AverageCandidateTimeMs", "AverageVerificationTimeMs", "AverageTotalTimeMs"}) {
        double sum = 0;
        for (const std::string group : {"Illumination", "Viewpoint"}) {
            const double count = std::stod(fields.at(group + "-QueryCount"));
            if (count) sum += count * std::stod(fields.at(group + "-" + time));
        }
        near(std::stod(fields.at(time)), sum / result.queries.size(), time);
    }
}

RunResult run_verify(const fs::path& executable, const fs::path& root,
                     const fs::path& split, const std::string& label,
                     const std::vector<std::string>& extra, bool expect_success = true) {
    const auto output = root / (label + ".txt");
    const auto console = root / (label + ".stdout");
    const auto errors = root / (label + ".stderr");
    std::vector<std::string> arguments{
        executable.string(), "-hp", (root / "hp").string(), "-split", split.string(),
        "-vocab", "4", "-S", "5", "-D", "0", "-set", "validation",
        "-C", "20", "-rho", "0.5", "-T", "100", "-seed", "1",
        "-cache", (root / "cache").string(), "-o", output.string()
    };
    arguments.insert(arguments.end(), extra.begin(), extra.end());
    const int code = run_process(arguments, console, errors);
    RunResult result{read_text(console), read_text(errors), {}, {}};
    check(code == (expect_success ? 0 : 1),
          label + ": unexpected verify exit status\n" + result.errors);
    if (expect_success) {
        std::ifstream input(output);
        check(input.is_open(), "verify did not produce results");
        std::string line;
        while (std::getline(input, line)) {
            const auto separator = line.find(": ");
            if (separator != std::string::npos) {
                const std::string key = line.substr(0, separator);
                const std::string value = line.substr(separator + 2);
                result.fields[key] = value;
                if (key == "Query") result.queries.emplace_back();
                if (!result.queries.empty()) result.queries.back()[key] = value;
            }
        }
        std::size_t candidate_limit = 20;
        for (std::size_t i = 0; i + 1 < arguments.size(); ++i) {
            if (arguments[i] == "-C") candidate_limit = std::stoul(arguments[i + 1]);
        }
        check_grouped_results(result, candidate_limit);
    }
    return result;
}

void copy_images(const fs::path& source, const fs::path& destination) {
    fs::create_directories(destination);
    for (int number = 1; number <= 6; ++number) {
        const std::string name = std::to_string(number) + ".ppm";
        fs::copy_file(source / name, destination / name);
    }
}

void check_same_results(const RunResult& expected, const RunResult& actual,
                        const std::string& label) {
    // Cache loading is outside measured search/verification. The times may
    // change, but all results of those computations must remain identical.
    auto without_times = [](const std::map<std::string, std::string>& fields) {
        std::map<std::string, std::string> values;
        for (const auto& [key, value] : fields) {
            if (key.find("Time") == std::string::npos) values.emplace(key, value);
        }
        return values;
    };
    check(without_times(expected.fields) == without_times(actual.fields),
          label + ": loading the index changed ranking/evaluation output");
    check(expected.queries.size() == actual.queries.size(), label + ": query count changed");
    for (std::size_t i = 0; i < expected.queries.size(); ++i) {
        check(without_times(expected.queries[i]) == without_times(actual.queries[i]),
              label + ": loading the index changed per-query output");
    }
}

void check_index_cache(const fs::path& executable, const fs::path& root,
                       const fs::path& split, const RunResult& exact_reference) {
    const auto exact = run_verify(executable, root, split, "exact_index_cache",
        {"-exact", "-index-cache", (root / "exact_index_cache").string()});
    check_same_results(exact_reference, exact, "exact index-cache option");

    const auto missing_path = run_verify(executable, root, split, "index_cache_missing_path",
        {"-exact", "-index-cache"}, false);
    check(missing_path.errors.find("-index-cache") != std::string::npos,
          "Missing index-cache path was not identified");
    const auto next_flag = run_verify(executable, root, split, "index_cache_next_flag",
        {"-exact", "-index-cache", "-tau", "3"}, false);
    check(next_flag.errors.find("-index-cache") != std::string::npos,
          "Index-cache path consumed the next CLI flag");

    struct CacheCase {
        std::string name;
        std::vector<std::string> method;
        std::vector<std::string> query_change;
        std::vector<std::string> build_change;
    };
    const std::vector<CacheCase> cases{
        {"lsh", {"-lsh", "-k", "2", "-L", "3", "-w", "0.5"},
            {"-C", "10", "-rho", "0.6"}, {"-k", "3"}},
        {"hypercube", {"-hypercube", "-kproj", "2", "-w", "0.5", "-M", "5", "-probes", "4"},
            {"-C", "10", "-M", "3", "-probes", "2"}, {"-kproj", "3"}},
        {"ivfflat", {"-ivfflat", "-kclusters", "2", "-nprobe", "2"},
            {"-C", "10", "-nprobe", "1"}, {"-kclusters", "3"}},
        {"ivfpq", {"-ivfpq", "-kclusters", "2", "-nprobe", "2", "-M", "2", "-nbits", "2"},
            {"-C", "10", "-nprobe", "1", "-T", "50"}, {"-nbits", "1"}}
    };
    for (const auto& test : cases) {
        const std::string label = "index_cache_" + test.name;
        const auto cache_directory = root / label;
        auto cached_arguments = test.method;
        cached_arguments.insert(cached_arguments.end(), {"-index-cache", cache_directory.string()});

        const auto reference = run_verify(executable, root, split, label + "_uncached", test.method);
        const auto fresh = run_verify(executable, root, split, label + "_miss", cached_arguments);
        check(fresh.console.find("Index cache: miss") != std::string::npos,
              label + ": first execution did not build the index");
        check_same_results(reference, fresh, label + " fresh");
        const auto restored = run_verify(executable, root, split, label + "_hit", cached_arguments);
        check(restored.console.find("Index cache: hit") != std::string::npos,
              label + ": second execution did not load the index");
        check_same_results(reference, restored, label + " restored");
        const auto restored_again = run_verify(executable, root, split, label + "_hit_again", cached_arguments);
        check(restored_again.console.find("Index cache: hit") != std::string::npos,
              label + ": repeated query execution invalidated the index");
        check_same_results(reference, restored_again, label + " restored again");

        // Capture the base snapshot before a changed construction setting
        // creates a second file. The snapshot must remain valid across queries.
        std::vector<fs::path> snapshots;
        for (const auto& entry : fs::recursive_directory_iterator(cache_directory)) {
            if (entry.is_regular_file()) snapshots.push_back(entry.path());
        }
        check(snapshots.size() == 1, label + ": expected one complete index snapshot");

        auto changed_query = cached_arguments;
        changed_query.insert(changed_query.end(), test.query_change.begin(), test.query_change.end());
        const auto query_cached = run_verify(executable, root, split, label + "_query_hit", changed_query);
        check(query_cached.console.find("Index cache: hit") != std::string::npos,
              label + ": query-only settings rebuilt the index");
        auto changed_reference = test.method;
        changed_reference.insert(changed_reference.end(), test.query_change.begin(), test.query_change.end());
        const auto query_reference = run_verify(executable, root, split, label + "_query_uncached", changed_reference);
        check_same_results(query_reference, query_cached, label + " changed query settings");

        auto changed_build = cached_arguments;
        changed_build.insert(changed_build.end(), test.build_change.begin(), test.build_change.end());
        const auto rebuilt = run_verify(executable, root, split, label + "_build_miss", changed_build);
        check(rebuilt.console.find("Index cache: miss") != std::string::npos,
              label + ": changed construction settings reused an incompatible index");

        // A damaged cache is a visible error, never silently treated as a hit
        // or replaced by an unreported fresh index.
        const auto contents = read_text(snapshots.front());
        check(contents.size() > 16, label + ": index snapshot unexpectedly small");
        std::ofstream damaged(snapshots.front(), std::ios::binary | std::ios::trunc);
        damaged.write(contents.data(), static_cast<std::streamsize>(contents.size() / 2));
        damaged.close();
        const auto corrupt = run_verify(executable, root, split, label + "_corrupt", cached_arguments, false);
        auto error = corrupt.errors;
        std::transform(error.begin(), error.end(), error.begin(),
            [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        check(error.find("cache") != std::string::npos || error.find("index") != std::string::npos,
              label + ": corruption did not produce a clear index-cache error");
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        fs::path source;
        fs::path executable = fs::absolute(argv[0]).parent_path() / "verify";
        for (int i = 1; i < argc; ++i) {
            const std::string argument = argv[i];
            check(i + 1 < argc, "Missing value for " + argument);
            if (argument == "--hp") source = fs::absolute(argv[++i]);
            else if (argument == "--verify") executable = fs::absolute(argv[++i]);
            else throw std::runtime_error("Unknown argument: " + argument);
        }
        check(!source.empty(), "Usage: test_homography_metrics_integration --hp <HPatches root> [--verify <executable>]");
        check(setenv("OMP_NUM_THREADS", "2", 1) == 0, "Cannot set test thread limit");
        TemporaryDirectory directory;
        const auto& root = directory.path;
        const auto hp = root / "hp";
        copy_images(source / "v_bird", hp / "v_bird");
        const auto evaluation = hp / "i_bologna";
        copy_images(source / "i_bologna", evaluation);
        for (int number = 2; number <= 6; ++number) {
            const std::string name = "H_1_" + std::to_string(number);
            fs::copy_file(source / "i_bologna" / name, evaluation / name);
        }
        const auto split = root / "split.txt";
        std::ofstream(split) << "v_bird train\ni_bologna validation\n";

        const auto original = run_verify(executable, root, split, "original", {"-exact"});
        const auto& metrics = original.fields;
        check(metrics.at("HomographyPairs") == "5", "Wrong full-pair denominator");
        const double valid_rate = std::stod(metrics.at("ValidHomographyRate"));
        const double accurate_rate = std::stod(metrics.at("AccurateHomographyRate5px"));
        check(valid_rate > 0 && valid_rate <= 1, "Expected a valid real-image estimate");
        check(accurate_rate >= 0 && accurate_rate <= valid_rate, "Accuracy exceeds validity");
        check(std::isfinite(std::stod(metrics.at("MeanCornerErrorPx"))), "Invalid mean error");

        // Exercise IVFPQ through main: five 4D BoVW vectors become just three
        // bytes (N=5, M=2, nbits=2), with no raw BoVW database left in memory.
        const auto packed = run_verify(executable, root, split, "packed_ivfpq",
            {"-ivfpq", "-kclusters", "2", "-nprobe", "2", "-M", "2", "-nbits", "2"});
        check(packed.console.find("IVFPQ raw BoVW payload bytes: 160\n") != std::string::npos,
              "Wrong original BoVW size");
        check(packed.console.find("IVFPQ packed code bytes: 3\n") != std::string::npos,
              "IVFPQ codes were not bit-packed");
        check(packed.console.find("IVFPQ retained raw BoVW vectors: 0\n") != std::string::npos,
              "Raw BoVW vectors were retained");
        check(packed.fields.at("Candidates") == "5", "Compressed index lost candidates");
        check(packed.fields.at("HomographyPairs") == "5", "IVFPQ verification is not connected");

        check_index_cache(executable, root, split, original);

        // Changing only GT must not alter matches, inliers, ranks or Recall/AP.
        for (int number = 2; number <= 6; ++number) {
            const auto path = evaluation / ("H_1_" + std::to_string(number));
            std::array<double, 9> values{};
            std::ifstream input(path);
            for (auto& value : values) check(bool(input >> value), "Invalid GT fixture");
            input.close();
            for (int column = 0; column < 3; ++column) {
                values[column] += 100 * values[6 + column];
                values[3 + column] += 100 * values[6 + column];
            }
            std::ofstream output(path);
            output << std::setprecision(17);
            for (int i = 0; i < 9; ++i) output << values[i] << (i % 3 == 2 ? '\n' : ' ');
        }
        const auto shifted = run_verify(executable, root, split, "shifted", {"-exact"});
        for (const auto& [key, value] : metrics) {
            if (key.starts_with("Before-") || key.starts_with("After-") ||
                key.starts_with("MeanBefore") || key.starts_with("MeanAfter")) {
                check(shifted.fields.at(key) == value, "Ground truth leaked into ranking");
            }
        }
        check(metrics.at("ValidHomographyRate") == shifted.fields.at("ValidHomographyRate"), "Validity changed");
        check(metrics.at("MeanCornerErrorPx") != shifted.fields.at("MeanCornerErrorPx"), "GT was not evaluated");

        const auto short_list = run_verify(executable, root, split, "short",
            {"-hypercube", "-M", "1", "-probes", "1", "-kproj", "1"});
        check(std::stoi(short_list.fields.at("Candidates")) <= 1, "Expected a short list");
        check(short_list.fields.at("HomographyPairs") == "5", "Unretrieved pairs were excluded");
        check(std::stod(short_list.fields.at("ValidHomographyRate")) <= 0.2, "Wrong short-list denominator");

        const std::regex successful(R"(Candidate i_bologna/([2-6]) \| Matches: [0-9]+ \| Inliers: ([0-9]+))");
        std::string image_number;
        for (std::sregex_iterator it(original.console.begin(), original.console.end(), successful), end; it != end; ++it) {
            if (std::stoi((*it)[2].str()) >= 4) {
                image_number = (*it)[1].str();
                break;
            }
        }
        check(!image_number.empty(), "Expected a successful relevant candidate");
        fs::remove(evaluation / ("H_1_" + image_number));
        const auto missing = run_verify(executable, root, split, "missing_gt", {"-exact"}, false);
        check(missing.errors.find("ground truth") != std::string::npos, "Missing GT was not reported");

        // Fifteen identical candidates with identity H. Some relevant pairs
        // must lie outside Top-10, but all Top-C pairs must be evaluated.
        const auto copies_split = root / "copies_split.txt";
        std::ofstream copies(copies_split);
        copies << "v_bird train\n";
        for (int index = 0; index < 3; ++index) {
            const std::string name = index == 2 ? "v_copy_2" : "i_copy_" + std::to_string(index);
            const auto sequence = hp / name;
            fs::create_directory(sequence);
            for (int number = 1; number <= 6; ++number) {
                fs::copy_file(source / "i_bologna/1.ppm", sequence / (std::to_string(number) + ".ppm"));
            }
            for (int number = 2; number <= 6; ++number) {
                std::ofstream(sequence / ("H_1_" + std::to_string(number))) << "1 0 0\n0 1 0\n0 0 1\n";
            }
            copies << name << " validation\n";
        }
        copies.close();
        const auto copied = run_verify(executable, root, copies_split, "outside_top10", {"-exact"});
        check(copied.fields.at("HomographyPairs") == "15", "Wrong pair count");
        check(std::stod(copied.fields.at("ValidHomographyRate")) == 1, "Pairs outside Top-10 were skipped");
        check(std::stod(copied.fields.at("AccurateHomographyRate5px")) == 1, "Identity H should be accurate");
        check(std::stod(copied.fields.at("MeanCornerErrorPx")) < 1e-6, "Expected identity corner error");
        const std::regex recall(R"(After-Recall@10: ([0-9.eE+\-]+))");
        int recall_count = 0;
        double recall_sum = 0;
        for (std::sregex_iterator it(copied.console.begin(), copied.console.end(), recall), end; it != end; ++it) {
            ++recall_count;
            recall_sum += std::stod((*it)[1].str());
        }
        check(recall_count == 3 && recall_sum < 3, "Fixture needs relevant pairs outside Top-10");

        // All 115 pairs fail for 23 blank query sequences. Failure contributes
        // to rates, but never contributes zero to the mean corner error.
        const auto blank_split = root / "blank_split.txt";
        std::ofstream blank_rows(blank_split);
        blank_rows << "v_bird train\n";
        for (int index = 0; index < 23; ++index) {
            const std::string name = "v_blank_" + std::to_string(index);
            const auto sequence = hp / name;
            fs::create_directory(sequence);
            for (int number = 1; number <= 6; ++number) {
                std::ofstream image(sequence / (std::to_string(number) + ".ppm"), std::ios::binary);
                image << "P6\n32 32\n255\n" << std::string(32 * 32 * 3, char(120));
            }
            blank_rows << name << " validation\n";
        }
        blank_rows.close();
        const auto failed = run_verify(executable, root, blank_split, "all_failed", {"-exact"});
        check(failed.fields.at("HomographyPairs") == "115", "Expected all 23*5 pairs");
        check(std::stod(failed.fields.at("ValidHomographyRate")) == 0, "Failure counted as valid");
        check(std::stod(failed.fields.at("AccurateHomographyRate5px")) == 0, "Failure counted as accurate");
        check(failed.fields.at("MeanCornerErrorPx") == "NA", "Failed mean must be NA");
        std::cout << "Homography metric integration tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
}
