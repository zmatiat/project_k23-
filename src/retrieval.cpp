#include "image_search/retrieval.hpp"
#include "image_search/dataset.hpp"
#include "image_search/exact_search.hpp"
#include "image_search/local_feature_reader.hpp"

#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace image_search {
namespace {

namespace fs = std::filesystem;
using Vectors = std::vector<std::vector<double>>;

std::size_t parse_count(const std::string& flag, const std::string& value) {
    std::size_t number{};
    const auto end = value.data() + value.size();
    const auto result = std::from_chars(value.data(), end, number);
    if (result.ec != std::errc{} || result.ptr != end) {
        throw std::invalid_argument("Invalid " + flag + ": " + value);
    }
    return number;
}

// Each visual word occupies one row of 128 floats. V is set during prepare.
std::size_t vector_dimension(const RetrievalOptions& options) {
    if (options.representation == "dino") return 384;
    constexpr auto word_bytes = 128 * sizeof(float);
    const auto bytes = fs::file_size(options.cache_dir / "vocab.f32");
    if (bytes == 0 || bytes % word_bytes != 0) {
        throw std::runtime_error("Invalid vocabulary size in vocab.f32");
    }
    return bytes / word_bytes;
}

Vectors read_vectors(const fs::path& path, std::size_t count, std::size_t dimension) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    static_assert(std::endian::native == std::endian::little);
    const auto bytes = fs::file_size(path);
    const auto row_bytes = dimension * sizeof(float);
    if (bytes % row_bytes != 0 || bytes / row_bytes != count) {
        throw std::runtime_error("Unexpected dimensions or row count in " + path.string());
    }

    std::ifstream input(path, std::ios::binary);
    std::vector<float> row(dimension);
    Vectors vectors;
    vectors.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        if (!input.read(reinterpret_cast<char*>(row.data()), row_bytes)) {
            throw std::runtime_error("Cannot read " + path.string());
        }
        for (float value : row) {
            if (!std::isfinite(value)) {
                throw std::runtime_error("Non-finite vector in " + path.string());
            }
        }
        vectors.emplace_back(row.begin(), row.end());
    }
    return vectors;
}

struct RetrievalData {
    std::vector<std::string> query_ids;
    Vectors queries;
    std::vector<std::string> database_ids;
    Vectors database;
    std::size_t distractors = 0;
};

RetrievalData load_retrieval_data(const RetrievalOptions& options) {
    const Dataset split(options.split_file);
    const LocalFeatureReader cache(options.cache_dir);
    const auto& rows = cache.rows();
    const auto path = options.cache_dir / (options.representation + ".f32");
    auto vectors = read_vectors(path, rows.size(), vector_dimension(options));

    // Global vectors use the manifest row number. "start" refers only to local.f32.
    std::unordered_map<std::string, std::size_t> index;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        index.emplace(rows[i].image_id, i);
    }

    RetrievalData data;
    const auto selected = options.split == "validation" ? DatasetType::Validation : DatasetType::Test;
    std::unordered_set<std::string> seen;
    for (const auto& sequence : split.all()) {
        if (!seen.insert(sequence.name).second || sequence.name == "mirflickr") {
            throw std::runtime_error("Duplicate or reserved sequence: " + sequence.name);
        }
        if (sequence.type != selected) continue;
        for (int view = 1; view <= 6; ++view) {
            const auto id = sequence.name + "/" + std::to_string(view);
            const auto entry = index.find(id);
            if (entry == index.end()) throw std::runtime_error("Missing cached image: " + id);
            if (view == 1) {
                data.query_ids.push_back(id);
                data.queries.push_back(std::move(vectors[entry->second]));
            } else {
                data.database_ids.push_back(id);
                data.database.push_back(std::move(vectors[entry->second]));
            }
        }
    }
    if (data.queries.empty()) throw std::runtime_error("Empty split: " + options.split);

    // Use the same prefix of eligible MIRFlickr IDs for both representations.
    for (std::size_t i = 0; i < rows.size() && data.distractors < options.distractors; ++i) {
        if (!rows[i].image_id.starts_with("mirflickr/") || rows[i].m == 0) continue;
        data.database_ids.push_back(rows[i].image_id);
        data.database.push_back(std::move(vectors[i]));
        ++data.distractors;
    }
    return data;
}

} // namespace

RetrievalOptions parse_retrieval_options(int argc, char* argv[]) {
    RetrievalOptions options;
    std::unordered_set<std::string> seen;
    for (int i = 2; i < argc; ++i) {
        const std::string flag = argv[i];
        if (!seen.insert(flag).second) throw std::invalid_argument("Duplicate option: " + flag);
        if (flag == "-exact") continue;
        if (++i >= argc || argv[i][0] == '-' || argv[i][0] == '\0') {
            throw std::invalid_argument("Missing value for " + flag);
        }
        const std::string value = argv[i];
        if (flag == "-cache") options.cache_dir = value;
        else if (flag == "-split") options.split_file = value;
        else if (flag == "-out") options.output_dir = value;
        else if (flag == "-set") options.split = value;
        else if (flag == "-repr") options.representation = value;
        else if (flag == "-D") options.distractors = parse_count(flag, value);
        else if (flag == "-C") options.candidates = parse_count(flag, value);
        else if (flag == "-mode") {
            if (value != "retrieval") throw std::invalid_argument("Expected -mode retrieval");
        } else {
            throw std::invalid_argument("Unsupported retrieval option: " + flag);
        }
    }
    for (const auto* flag : {"-cache", "-split", "-out", "-set", "-repr", "-D", "-exact"}) {
        if (!seen.contains(flag)) throw std::invalid_argument(std::string("Required: ") + flag);
    }
    if (options.split != "validation" && options.split != "test") {
        throw std::invalid_argument("Expected -set validation or test");
    }
    if (options.representation != "bovw" && options.representation != "dino") {
        throw std::invalid_argument("Expected -repr bovw or dino");
    }
    if (options.candidates < 10) throw std::invalid_argument("-C must be at least 10");
    return options;
}

void run_retrieval(const RetrievalOptions& options) {
    const auto data = load_retrieval_data(options);
    fs::create_directories(options.output_dir);
    const auto path = options.output_dir / "pairs.tsv";
    if (fs::exists(path)) throw std::runtime_error("pairs.tsv already exists. Choose a new -out");
    std::ofstream pairs(path);
    if (!pairs) throw std::runtime_error("Cannot create " + path.string());
    std::cout << "Exact " << options.representation << ", dimensions: " << data.queries.front().size() << ", queries: " << data.queries.size() << ", database: " << data.database.size() << ", distractors: " << data.distractors << "/" << options.distractors << '\n';

    for (std::size_t q = 0; q < data.queries.size(); ++q) {
        const auto start = std::chrono::steady_clock::now();
        const auto ranked = exact_search(data.queries[q], data.database, options.candidates);
        const auto elapsed = std::chrono::steady_clock::now() - start;
        const double search_ms = std::chrono::duration<double, std::milli>(elapsed).count();
        for (std::size_t i = 0; i < ranked.size(); ++i) {
            pairs << data.query_ids[q] << '\t' << data.database_ids.at(ranked[i].index) << '\t' << i + 1 << '\n';
        }
        std::cout << data.query_ids[q] << " candidates: " << ranked.size() << ", search_ms: " << search_ms << '\n';
    }
    pairs.close();
    if (!pairs) throw std::runtime_error("Failed writing " + path.string());
    std::cout << "Initial ranking saved to " << path.string() << '\n';
}

} // namespace image_search
