#include "image_search/index_cache.hpp"
#include "image_search/index_io.hpp"
#include "image_search/ivfflat.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <cstdlib>

namespace fs = std::filesystem;
using namespace image_search;
namespace {

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template<class Function>
void rejects(Function action) {
    bool rejected = false;
    try { action(); }
    catch (const std::runtime_error&) { rejected = true; }
    check(rejected, "Invalid cache was accepted");
}

struct TemporaryDirectory {
    fs::path path;
    TemporaryDirectory() {
        std::string pattern = (fs::temp_directory_path() / "k23_index_cache_XXXXXX").string();
        const char* created = ::mkdtemp(pattern.data());
        check(created != nullptr, "Cannot create index cache test directory");
        path = created;
    }
    ~TemporaryDirectory() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

struct Fixture {
    std::vector<std::vector<double>> database{
        {0.1, 0.2, 0.3, 0.4}, {0.3, 0.1, 0.2, 0.4},
        {0.2, 0.3, 0.4, 0.1}, {0.4, 0.3, 0.2, 0.1},
        {0.7, 0.1, 0.1, 0.1}, {0.1, 0.7, 0.1, 0.1},
        {0.1, 0.1, 0.7, 0.1}, {0.1, 0.1, 0.1, 0.7}};
    std::vector<std::string> ids;
    cv::Mat vocabulary = cv::Mat(4, 128, CV_32F, cv::Scalar(0.25));
    Fixture() {
        for (std::size_t i = 0; i < database.size(); ++i) ids.push_back("i_fixture/" + std::to_string(i));
    }
};

IndexCacheConfig config_for(const std::string& method) {
    IndexCacheConfig config;
    config.method = method;
    config.seed = 47;
    config.k = 2;
    config.L = 3;
    config.w = 0.7;
    config.kproj = 3;
    config.kclusters = 2;
    config.pq_subspaces = 2;
    config.nbits = 2;
    return config;
}

CachedIndex build(const Fixture& fixture, const IndexCacheConfig& config) {
    CachedIndex index;
    if (config.method == "lsh") {
        index.lsh = std::make_unique<LSH>(config.k, config.L, config.w, 4,
                                        static_cast<int>(fixture.database.size()), config.seed);
        index.lsh->build(fixture.database);
    } else if (config.method == "hypercube") {
        index.hypercube = std::make_unique<Hypercube>(config.kproj, config.w, 4, config.seed);
        index.hypercube->build(fixture.database);
    } else {
        index.ivf_centers = build_ivfflat_centers(fixture.database, config.kclusters, config.seed);
        index.inverted_lists = build_inverted_lists(fixture.database, index.ivf_centers);
        if (config.method == "ivfpq") {
            const auto residuals = build_ivfpq_residuals(fixture.database, index.ivf_centers, index.inverted_lists);
            index.pq_codebooks = train_pq_codebooks(residuals, config.pq_subspaces, 1 << config.nbits, config.seed);
            index.pq_codes = encode_pq_database(residuals, index.pq_codebooks, config.nbits);
        }
    }
    return index;
}

std::vector<RankedResult> search(const CachedIndex& index, const std::string& method,
    const Fixture& fixture, const std::vector<double>& query, int probe, std::size_t limit) {
    if (method == "ivfflat") return ivfflat_search(query, fixture.database, index.ivf_centers, index.inverted_lists, probe, limit);
    if (method == "ivfpq") return ivfpq_search(query, index.pq_codes, index.ivf_centers, index.inverted_lists, index.pq_codebooks, probe, limit);
    const auto results = method == "lsh" ? index.lsh->search(query, fixture.database, limit)
        : index.hypercube->search(query, fixture.database, 6, probe, limit);
    std::vector<RankedResult> converted;
    for (const auto& result : results) converted.push_back({static_cast<std::size_t>(result.first), result.second});
    return converted;
}

void same_results(const std::vector<RankedResult>& before, const std::vector<RankedResult>& after) {
    check(before.size() == after.size(), "Loaded index changed result count");
    for (std::size_t i = 0; i < before.size(); ++i) {
        check(before[i].index == after[i].index && before[i].distance == after[i].distance,
              "Loaded index changed ranking or distance");
    }
}

void fingerprint_checks(const Fixture& fixture, const IndexCacheConfig& config) {
    const auto key = index_cache_key(config, fixture.vocabulary, fixture.ids, fixture.database);
    auto ids = fixture.ids;
    ids[0] += "changed";
    check(index_cache_key(config, fixture.vocabulary, ids, fixture.database) != key, "ID change did not invalidate cache");
    ids = fixture.ids;
    auto vectors = fixture.database;
    std::swap(ids[0], ids[1]);
    std::swap(vectors[0], vectors[1]);
    check(index_cache_key(config, fixture.vocabulary, ids, vectors) != key, "Database order did not invalidate cache");
    vectors = fixture.database;
    vectors.back().back() = std::nextafter(vectors.back().back(), 1.0);
    check(index_cache_key(config, fixture.vocabulary, fixture.ids, vectors) != key, "Vector change did not invalidate cache");
    auto vocabulary = fixture.vocabulary.clone();
    vocabulary.at<float>(3, 127) = std::nextafter(vocabulary.at<float>(3, 127), 1.0f);
    check(index_cache_key(config, vocabulary, fixture.ids, fixture.database) != key, "Vocabulary change did not invalidate cache");
    auto changed = config;
    ++changed.seed;
    check(index_cache_key(changed, fixture.vocabulary, fixture.ids, fixture.database) != key, "Seed change did not invalidate cache");
    changed = config;
    if (config.method == "lsh") ++changed.L;
    else if (config.method == "hypercube") ++changed.kproj;
    else ++changed.kclusters;
    check(index_cache_key(changed, fixture.vocabulary, fixture.ids, fixture.database) != key, "Build setting change did not invalidate cache");
    if (config.method == "ivfpq") {
        changed = config;
        ++changed.nbits;
        check(index_cache_key(changed, fixture.vocabulary, fixture.ids, fixture.database) != key, "PQ bit width did not invalidate cache");
    }
    // Irrelevant settings from another method must not create cache misses.
    changed = config;
    if (config.method == "lsh" || config.method == "hypercube") {
        changed.kclusters += 5;
        changed.pq_subspaces += 5;
        changed.nbits += 1;
        if (config.method == "hypercube") { changed.k += 3; changed.L += 3; }
        else changed.kproj += 3;
    } else {
        changed.w += 0.5;
        changed.k += 3;
        changed.L += 3;
        changed.kproj += 3;
        if (config.method == "ivfflat") { changed.pq_subspaces += 5; changed.nbits += 1; }
    }
    check(index_cache_key(changed, fixture.vocabulary, fixture.ids, fixture.database) == key,
          "Irrelevant build settings changed the cache key");
}

std::string read_file(const fs::path& file) {
    std::ifstream input(file, std::ios::binary);
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

void write_file(const fs::path& file, const std::string& bytes) {
    std::ofstream output(file, std::ios::binary | std::ios::trunc);
    output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

void append_checksum(std::string& bytes) {
    std::uint64_t hash = UINT64_C(14695981039346656037);
    for (const unsigned char value : bytes) { hash ^= value; hash *= UINT64_C(1099511628211); }
    for (unsigned i = 0; i < 8; ++i) bytes.push_back(static_cast<char>(hash >> (i * 8)));
}

void corruption_checks(const fs::path& file, const std::string& key,
    const IndexCacheConfig& config, const Fixture& fixture) {
    const auto original = read_file(file);
    const auto load = [&] { load_index_cache(file, key, config, fixture.database.size(), 4); };
    auto changed = original;
    changed[changed.size() / 2] ^= 0x10;
    write_file(file, changed);
    rejects(load);
    write_file(file, original.substr(0, original.size() / 2));
    rejects(load);
    // Even a valid checksum cannot legitimize trailing data or a wrong version.
    changed = original.substr(0, original.size() - 8);
    changed += "extra";
    append_checksum(changed);
    write_file(file, changed);
    rejects(load);
    changed = original.substr(0, original.size() - 8);
    changed[8] = 2;
    append_checksum(changed);
    write_file(file, changed);
    rejects(load);
    write_file(file, original);
    rejects([&] { load_index_cache(file, "different-key", config, fixture.database.size(), 4); });
    rejects([&] { load_index_cache(file, key, config, fixture.database.size() + 1, 4); });
    auto wrong = config;
    ++wrong.seed;
    rejects([&] { load_index_cache(file, key, wrong, fixture.database.size(), 4); });
    load();
}

void packed_roundtrips() {
    for (int nbits = 1; nbits <= 8; ++nbits) {
        PqCodes codes(5, 3, nbits);
        for (std::size_t i = 0; i < 5; ++i) {
            for (std::size_t m = 0; m < 3; ++m) codes.set(i, m, (i * 13 + m * 7) & ((1u << nbits) - 1u));
        }
        std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
        index_io::Writer writer(stream);
        codes.save(writer);
        stream.seekg(0);
        index_io::Reader reader(stream);
        const auto restored = PqCodes::load(reader, 5, 3, nbits);
        check(restored.storage_bytes() == codes.storage_bytes() && reader.remaining() == 0, "PQ serialization expanded packed codes");
        for (std::size_t i = 0; i < 5; ++i) check(restored.code(i) == codes.code(i), "PQ serialization changed codes");
    }
}

} // namespace

int main() try {
    TemporaryDirectory directory;
    const Fixture fixture;
    packed_roundtrips();
    for (const std::string method : {"lsh", "hypercube", "ivfflat", "ivfpq"}) {
        const auto config = config_for(method);
        const auto key = index_cache_key(config, fixture.vocabulary, fixture.ids, fixture.database);
        const auto file = directory.path / method / (key + ".idx");
        fingerprint_checks(fixture, config);
        check(!load_index_cache(file, key, config, fixture.database.size(), 4), "Missing index should be a cache miss");
        auto fresh = build(fixture, config);
        save_index_cache(file, key, config, fixture.database.size(), 4, fresh);
        auto loaded = load_index_cache(file, key, config, fixture.database.size(), 4);
        check(bool(loaded), "Saved index was not loaded");
        // Large negative/positive queries create previously unseen Hypercube
        // projection cells. Their random assignments must remain identical.
        const std::vector<std::vector<double>> queries{
            fixture.database[0], {0.2, 0.15, 0.4, 0.25}, {40, -30, 20, -10}, {-100, 80, -60, 40}};
        for (const auto& query : queries) {
            for (const int probe : {1, 2}) {
                for (std::size_t limit : {2u, 10u}) same_results(
                    search(fresh, method, fixture, query, probe, limit),
                    search(*loaded, method, fixture, query, probe, limit));
            }
        }
        if (method == "ivfpq") {
            check(loaded->pq_codes.storage_bytes() == 4, "Cached 8x2x2-bit PQ payload must remain four bytes");
        }
        // Saving a populated Hypercube query state also preserves continuation.
        save_index_cache(file, key, config, fixture.database.size(), 4, fresh);
        loaded = load_index_cache(file, key, config, fixture.database.size(), 4);
        same_results(search(fresh, method, fixture, {-250, 300, -450, 500}, 2, 5),
                     search(*loaded, method, fixture, {-250, 300, -450, 500}, 2, 5));
        corruption_checks(file, key, config, fixture);
        for (const auto& entry : fs::directory_iterator(file.parent_path())) {
            check(entry.path() == file, "Temporary index cache file was left behind");
        }
    }
    std::cout << "Index cache tests passed\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "FAILED: " << error.what() << '\n';
    return 1;
}
