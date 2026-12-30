#include "image_search/retrieval.hpp"
#include "image_search/dataset.hpp"
#include "image_search/exact_search.hpp"
#include "image_search/index_cache.hpp"
#include "image_search/ivfflat.hpp"
#include "image_search/kmeans.hpp"
#include "image_search/local_feature_reader.hpp"

#include <algorithm>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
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
    Vectors training;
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
    const bool needs_training = options.method == "ivfflat" || options.method == "ivfpq";
    const auto selected = options.split == "validation" ? DatasetType::Validation : DatasetType::Test;
    std::unordered_set<std::string> seen;
    for (const auto& sequence : split.all()) {
        if (!seen.insert(sequence.name).second || sequence.name == "mirflickr") {
            throw std::runtime_error("Duplicate or reserved sequence: " + sequence.name);
        }
        const bool train = sequence.type == DatasetType::Train;
        if (sequence.type != selected && !(train && needs_training)) continue;
        for (int view = 1; view <= 6; ++view) {
            const auto id = sequence.name + "/" + std::to_string(view);
            const auto entry = index.find(id);
            if (entry == index.end()) throw std::runtime_error("Missing cached image: " + id);
            if (train) {
                // All six views contribute to training, including I1.
                data.training.push_back(std::move(vectors[entry->second]));
            } else if (view == 1) {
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

// Learn both coarse centroids and PQ residual codebooks exclusively on training images.
void train_ivf(CachedIndex& index, Vectors training, const RetrievalOptions& options) {
    if (training.size() < static_cast<std::size_t>(options.clusters)) {
        throw std::invalid_argument("Too few training images for -kclusters");
    }
    const int dims = static_cast<int>(training.front().size());
    const bool pq = options.method == "ivfpq";
    if (pq && dims % options.subspaces != 0) {
        throw std::invalid_argument("-m must divide the representation dimension");
    }
    if (pq && training.size() < (1u << options.nbits)) {
        throw std::invalid_argument("Too few training images for 2^nbits PQ centroids");
    }
    cv::Mat samples(static_cast<int>(training.size()), dims, CV_32F);
    for (int i = 0; i < samples.rows; ++i) {
        std::copy(training[i].begin(), training[i].end(), samples.ptr<float>(i));
    }
    index.ivf_centers = train_kmeans(samples, options.clusters, options.seed, 50);
    if (pq) {
        const auto lists = build_inverted_lists(training, index.ivf_centers);
        const auto residuals = build_ivfpq_residuals(std::move(training), index.ivf_centers, lists);
        index.pq_codebooks = train_pq_codebooks(residuals, options.subspaces,
                                                1 << options.nbits, options.seed);
    }
}

void build_index(CachedIndex& index, Vectors& database, const RetrievalOptions& options) {
    const int dims = static_cast<int>(database.front().size());
    if (options.method == "lsh") {
        index.lsh = std::make_unique<LSH>(options.k, options.tables, options.width,
                                          dims, database.size(), options.seed);
        index.lsh->build(database);
    } else if (options.method == "hypercube") {
        index.hypercube = std::make_unique<Hypercube>(options.k, options.width, dims, options.seed);
        index.hypercube->build(database);
    } else {
        index.inverted_lists = build_inverted_lists(database, index.ivf_centers);
        if (options.method == "ivfpq") {
            // Reuse the database buffer for residuals and retain only the packed codes.
            const auto residuals = build_ivfpq_residuals(std::move(database), index.ivf_centers,
                                                         index.inverted_lists);
            index.pq_codes = encode_pq_database(residuals, index.pq_codebooks, options.nbits);
        }
    }
}

std::vector<RankedResult> search_index(const CachedIndex& index, const RetrievalOptions& options,
                                       const std::vector<double>& query, const Vectors& database) {
    const auto count = options.candidates;
    if (options.method == "exact") return exact_search(query, database, count);
    if (options.method == "ivfflat") {
        return ivfflat_search(query, database, index.ivf_centers, index.inverted_lists,
                              options.nprobe, count);
    }
    if (options.method == "ivfpq") {
        return ivfpq_search(query, index.pq_codes, index.ivf_centers, index.inverted_lists,
                            index.pq_codebooks, options.nprobe, count);
    }
    const auto hits = index.lsh
        ? index.lsh->search(query, database, count)
        : index.hypercube->search(query, database, options.max_vectors, options.probes, count);
    std::vector<RankedResult> ranked;
    ranked.reserve(hits.size());
    for (const auto& [id, distance] : hits) {
        ranked.push_back({static_cast<std::size_t>(id), distance});
    }
    return ranked;
}

using Parameters = std::unordered_map<std::string, std::string>;

void parse_index_options(RetrievalOptions& options, Parameters& params) {
    auto take = [&](const std::string& flag) {
        auto entry = params.extract(flag);
        if (!entry) throw std::invalid_argument("Required for " + options.method + ": " + flag);
        return std::string(entry.mapped());
    };
    auto positive = [&](const std::string& flag) {
        const auto n = parse_count(flag, take(flag));
        if (n == 0 || n > std::numeric_limits<int>::max()) {
            throw std::invalid_argument("Expected a positive integer for " + flag);
        }
        return static_cast<int>(n);
    };
    if (options.method == "lsh" || options.method == "hypercube") {
        options.k = positive("-k");
        const auto width = take("-w");
        const auto end = width.data() + width.size();
        const auto result = std::from_chars(width.data(), end, options.width);
        if (result.ec != std::errc{} || result.ptr != end ||
            !std::isfinite(options.width) || options.width <= 0) {
            throw std::invalid_argument("Expected a finite positive -w");
        }
        if (options.method == "lsh") {
            options.tables = positive("-L");
        } else {
            if (options.k >= 31) throw std::invalid_argument("Hypercube needs -k < 31");
            options.probes = positive("-probes");
            options.max_vectors = positive("-M");
        }
    } else if (options.method == "ivfflat" || options.method == "ivfpq") {
        options.clusters = positive("-kclusters");
        options.nprobe = positive("-nprobe");
        if (options.nprobe > options.clusters) {
            throw std::invalid_argument("-nprobe exceeds -kclusters");
        }
        if (options.method == "ivfpq") {
            options.subspaces = positive("-m");
            options.nbits = positive("-nbits");
            if (options.nbits > 8) throw std::invalid_argument("PQ supports 1..8 bits");
        }
    }
    if (!params.empty()) throw std::invalid_argument("Unexpected option: " + params.begin()->first);
}

} // namespace

RetrievalOptions parse_retrieval_options(int argc, char* argv[]) {
    RetrievalOptions options;
    Parameters params;
    std::unordered_set<std::string> seen;
    for (int i = 2; i < argc; ++i) {
        const std::string flag = argv[i];
        if (!seen.insert(flag).second) throw std::invalid_argument("Duplicate option: " + flag);
        if (flag == "-exact" || flag == "-lsh" || flag == "-hypercube" ||
            flag == "-ivfflat" || flag == "-ivfpq") {
            if (!options.method.empty()) throw std::invalid_argument("Choose only one method");
            options.method = flag.substr(1);
            continue;
        }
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
        else if (flag == "-seed") {
            const auto seed = parse_count(flag, value);
            if (seed > std::numeric_limits<unsigned>::max()) throw std::invalid_argument("Invalid seed");
            options.seed = static_cast<unsigned>(seed);
        } else if (flag == "-mode") {
            if (value != "retrieval") throw std::invalid_argument("Expected -mode retrieval");
        } else {
            params.emplace(flag, value);
        }
    }
    if (options.method.empty()) throw std::invalid_argument("Missing retrieval method");
    parse_index_options(options, params);
    for (const auto* flag : {"-cache", "-split", "-out", "-set", "-repr", "-D"}) {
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
    const auto path = options.output_dir / "pairs.tsv";
    if (fs::exists(path)) throw std::runtime_error("pairs.tsv already exists. Choose a new -out");
    auto data = load_retrieval_data(options);
    std::cout << options.method << " " << options.representation
              << ", dimensions: " << data.queries.front().size()
              << ", queries: " << data.queries.size() << ", database: " << data.database.size()
              << ", distractors: " << data.distractors << "/" << options.distractors << '\n';

    using Clock = std::chrono::steady_clock;
    using Milliseconds = std::chrono::duration<double, std::milli>;
    CachedIndex index;
    if (options.method == "ivfflat" || options.method == "ivfpq") {
        std::cout << "IVF training images: " << data.training.size() << '\n';
        const auto start = Clock::now();
        train_ivf(index, std::move(data.training), options);
        std::cout << "training_ms: " << Milliseconds(Clock::now() - start).count() << '\n';
    }
    if (options.method != "exact") {
        const auto start = Clock::now();
        build_index(index, data.database, options);
        std::cout << "index_build_ms: " << Milliseconds(Clock::now() - start).count() << '\n';
    }
    fs::create_directories(options.output_dir);
    std::ofstream pairs(path);
    if (!pairs) throw std::runtime_error("Cannot create " + path.string());

    for (std::size_t q = 0; q < data.queries.size(); ++q) {
        const auto start = Clock::now();
        const auto ranked = search_index(index, options, data.queries[q], data.database);
        const double search_ms = Milliseconds(Clock::now() - start).count();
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
