#include "image_search/retrieval.hpp"
#include "image_search/dataset.hpp"
#include "image_search/exact_search.hpp"
#include "image_search/evaluation.hpp"
#include "image_search/index_cache.hpp"
#include "image_search/ivfflat.hpp"
#include "image_search/kmeans.hpp"
#include "image_search/local_feature_reader.hpp"
#include "image_search/timing.hpp"

#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <fstream>
#include <iomanip>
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
    std::vector<std::vector<std::size_t>> relevant;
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
                data.relevant.emplace_back();
            } else {
                // Views 2..6 of this sequence are the five relevant database IDs.
                data.relevant.back().push_back(data.database_ids.size());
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

// Each database index identifies exactly one image in both rankings.
double overlap_fraction(const std::vector<std::size_t>& hits,
                        const std::vector<RankedResult>& reference) {
    std::unordered_set<std::size_t> ids(hits.begin(), hits.end());
    std::size_t common = 0;
    for (const auto& result : reference) common += ids.contains(result.index);
    return static_cast<double>(common) / reference.size();
}

void print_summary(const std::vector<RetrievalMetrics>& rows, std::size_t requested) {
    auto mean = [&](double RetrievalMetrics::*field) {
        double sum = 0;
        for (const auto& row : rows) sum += row.*field;
        return sum / rows.size();
    };
    const auto short_lists = std::count_if(rows.begin(), rows.end(), [&](const auto& row) {
        return row.candidates < requested;
    });
    std::cout << "Mean Recall@C: " << mean(&RetrievalMetrics::recall_c)
              << "\nMean ANN overlap@C: " << mean(&RetrievalMetrics::ann_overlap_c)
              << "\nMean Recall@5 before: " << mean(&RetrievalMetrics::r5_before)
              << "\nMean Recall@10 before: " << mean(&RetrievalMetrics::r10_before)
              << "\nmAP@10 before: " << mean(&RetrievalMetrics::ap10_before)
              << "\nMean search_ms: " << mean(&RetrievalMetrics::search_ms)
              << "\nQueries with fewer than C candidates: " << short_lists
              << " / " << rows.size() << '\n';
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

std::vector<RetrievalMetrics> run_retrieval(const RetrievalOptions& options) {
    const auto run_start = TimingClock::now();
    const auto path = options.output_dir / "pairs.tsv";
    const auto metrics_path = options.output_dir / "retrieval.tsv";
    if (fs::exists(path) || fs::exists(metrics_path)) {
        throw std::runtime_error("Retrieval output already exists. Choose a new -out");
    }
    auto io_start = TimingClock::now();
    auto data = load_retrieval_data(options);
    std::cout << "retrieval_cache_load_ms: " << elapsed_ms(io_start) << '\n';
    std::cout << options.method << " " << options.representation
              << ", dimensions: " << data.queries.front().size()
              << ", queries: " << data.queries.size() << ", database: " << data.database.size()
              << ", distractors: " << data.distractors << "/" << options.distractors << '\n';

    // IVFPQ consumes the raw database during encoding. Keep only the exact
    // Top-C reference lists, outside all index construction and search timers.
    std::vector<std::vector<RankedResult>> references;
    if (options.method != "exact") {
        const auto start = TimingClock::now();
        for (const auto& query : data.queries) {
            references.push_back(exact_search(query, data.database, options.candidates));
        }
        std::cout << "exact_reference_ms: " << elapsed_ms(start) << '\n';
    }
    CachedIndex index;
    if (options.method == "ivfflat" || options.method == "ivfpq") {
        std::cout << "IVF training images: " << data.training.size() << '\n';
        const auto start = TimingClock::now();
        train_ivf(index, std::move(data.training), options);
        std::cout << "training_ms: " << elapsed_ms(start) << '\n';
    }
    if (options.method != "exact") {
        const auto start = TimingClock::now();
        build_index(index, data.database, options);
        std::cout << "index_build_ms: " << elapsed_ms(start) << '\n';
    }
    io_start = TimingClock::now();
    fs::create_directories(options.output_dir);
    std::ofstream metrics(metrics_path);
    if (!metrics) throw std::runtime_error("Cannot create " + metrics_path.string());
    metrics << std::setprecision(std::numeric_limits<double>::max_digits10);
    std::vector<RetrievalMetrics> rows;
    std::ofstream pairs(path);
    if (!pairs) throw std::runtime_error("Cannot create " + path.string());
    double output_io_ms = elapsed_ms(io_start);

    for (std::size_t q = 0; q < data.queries.size(); ++q) {
        const auto start = TimingClock::now();
        const auto ranked = search_index(index, options, data.queries[q], data.database);
        const double search_ms = elapsed_ms(start);
        std::vector<std::size_t> hits;
        hits.reserve(ranked.size());
        for (const auto& candidate : ranked) hits.push_back(candidate.index);
        io_start = TimingClock::now();
        for (std::size_t i = 0; i < ranked.size(); ++i) {
            pairs << data.query_ids[q] << '\t' << data.database_ids.at(ranked[i].index) << '\t' << i + 1 << '\n';
        }
        output_io_ms += elapsed_ms(io_start);
        const auto& relevant = data.relevant[q];
        const double overlap = options.method == "exact" ? 1.0 : overlap_fraction(hits, references[q]);
        rows.push_back({data.query_ids[q], hits.size(), recall_at_k(hits, relevant, options.candidates), overlap, recall_at_k(hits, relevant, 5), recall_at_k(hits, relevant, 10), precision_at_k(hits, relevant, 10), search_ms});
        const auto& row = rows.back();
        io_start = TimingClock::now();
        metrics << row.query_id << '\t' << row.candidates << '\t' << row.recall_c << '\t' << row.ann_overlap_c << '\t' << row.r5_before << '\t' << row.r10_before << '\t' << row.ap10_before << '\t' << row.search_ms << '\n';
        output_io_ms += elapsed_ms(io_start);
        std::cout << data.query_ids[q] << " candidates: " << ranked.size() << ", search_ms: " << search_ms << '\n';
    }
    io_start = TimingClock::now();
    pairs.close();
    metrics.close();
    output_io_ms += elapsed_ms(io_start);
    if (!metrics) throw std::runtime_error("Failed writing " + metrics_path.string());
    if (!pairs) throw std::runtime_error("Failed writing " + path.string());
    std::cout << "Initial ranking saved to " << path.string() << '\n';
    print_summary(rows, options.candidates);
    std::cout << "retrieval_output_io_ms: " << output_io_ms
              << "\nretrieval_total_ms: " << elapsed_ms(run_start) << '\n';
    return rows;
}

} // namespace image_search
