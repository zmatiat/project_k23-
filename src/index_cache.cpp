#include "image_search/index_cache.hpp"
#include "image_search/index_io.hpp"

#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <streambuf>
#include <system_error>
#include <unistd.h>

namespace image_search {
namespace {

constexpr std::array<std::uint8_t, 8> magic{'K', '2', '3', 'I', 'D', 'X', '0', '1'};
constexpr std::uint64_t format_version = 1;
constexpr std::uint64_t fnv_offset = UINT64_C(14695981039346656037);
constexpr std::uint64_t fnv_prime = UINT64_C(1099511628211);

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void validate_context(const IndexCacheConfig& config, std::size_t count, std::size_t dimensions) {
    require(count > 0 && count <= static_cast<std::size_t>(std::numeric_limits<int>::max()), "Index cache needs a nonempty database with int-sized IDs");
    require(dimensions > 0 && dimensions <= static_cast<std::size_t>(std::numeric_limits<int>::max()), "Invalid index cache dimension");
    const auto& method = config.method;
    require(method == "lsh" || method == "hypercube" || method == "ivfflat" || method == "ivfpq", "Index caching supports LSH, Hypercube, IVFFlat and IVFPQ");
    if (method == "lsh" || method == "hypercube") {
        require(std::isfinite(config.w) && config.w > 0, "Invalid hash width for index cache");
    }
    if (method == "lsh") require(config.k > 0 && config.L > 0, "Invalid LSH cache settings");
    if (method == "hypercube") require(config.kproj > 0 && config.kproj < 31, "Invalid Hypercube cache settings");
    if (method == "ivfflat" || method == "ivfpq") {
        require(config.kclusters > 0 && static_cast<std::size_t>(config.kclusters) <= count, "Invalid IVF cluster count for index cache");
    }
    if (method == "ivfpq") {
        require(config.pq_subspaces > 0 && dimensions % static_cast<std::size_t>(config.pq_subspaces) == 0 && config.nbits > 0 && config.nbits <= 8 && (std::size_t{1} << config.nbits) <= count, "Invalid PQ dimensions or codebook size for index cache");
    }
}

void write_config(index_io::Writer& writer, const IndexCacheConfig& config) {
    writer.text(config.method);
    writer.u64(config.seed);
    if (config.method == "lsh") {
        writer.i64(config.k);
        writer.i64(config.L);
        writer.real(config.w);
    } else if (config.method == "hypercube") {
        writer.i64(config.kproj);
        writer.real(config.w);
    } else if (config.method == "ivfflat" || config.method == "ivfpq") {
        writer.i64(config.kclusters);
        if (config.method == "ivfpq") {
            writer.i64(config.pq_subspaces);
            writer.i64(config.nbits);
        }
    }
}

std::string config_bytes(const IndexCacheConfig& config) {
    std::ostringstream stream(std::ios::binary);
    index_io::Writer writer(stream);
    write_config(writer, config);
    return stream.str();
}

// Feed the fingerprint as a stream, rather than building another copy of the
// database in memory just to hash it.
class FingerprintBuffer final : public std::streambuf {
public:
    std::uint64_t value = fnv_offset;
protected:
    std::streamsize xsputn(const char* data, std::streamsize count) override {
        for (std::streamsize i = 0; i < count; ++i) {
            value ^= static_cast<unsigned char>(data[i]);
            value *= fnv_prime;
        }
        return count;
    }
    int_type overflow(int_type character) override {
        if (!traits_type::eq_int_type(character, traits_type::eof())) {
            const char byte = traits_type::to_char_type(character);
            xsputn(&byte, 1);
        }
        return traits_type::not_eof(character);
    }
};

std::uint64_t file_checksum(std::istream& stream, std::uint64_t byte_count) {
    std::array<char, 65536> buffer;
    std::uint64_t hash = fnv_offset;
    while (byte_count) {
        const auto take = static_cast<std::streamsize>(std::min<std::uint64_t>(byte_count, buffer.size()));
        stream.read(buffer.data(), take);
        require(bool(stream), "Truncated index cache while checking checksum");
        for (std::streamsize i = 0; i < take; ++i) {
            hash ^= static_cast<unsigned char>(buffer[static_cast<std::size_t>(i)]);
            hash *= fnv_prime;
        }
        byte_count -= static_cast<std::uint64_t>(take);
    }
    return hash;
}

void validate_matrix(const cv::Mat& matrix, std::size_t rows, std::size_t columns) {
    require(matrix.type() == CV_32F && matrix.rows == static_cast<int>(rows) && matrix.cols == static_cast<int>(columns) && cv::checkRange(matrix), "Invalid float matrix in index cache");
}

void write_matrix(index_io::Writer& writer, const cv::Mat& matrix) {
    writer.u64(static_cast<std::uint64_t>(matrix.rows));
    writer.u64(static_cast<std::uint64_t>(matrix.cols));
    for (int row = 0; row < matrix.rows; ++row) {
        for (int column = 0; column < matrix.cols; ++column) writer.real32(matrix.at<float>(row, column));
    }
}

cv::Mat read_matrix(index_io::Reader& reader, std::size_t rows, std::size_t columns) {
    require(reader.u64() == rows && reader.u64() == columns, "Index cache matrix shape does not match");
    require(rows > 0 && columns > 0 && rows <= reader.remaining() / 4 / columns, "Truncated index cache matrix");
    cv::Mat result(static_cast<int>(rows), static_cast<int>(columns), CV_32F);
    for (int row = 0; row < result.rows; ++row) {
        for (int column = 0; column < result.cols; ++column) result.at<float>(row, column) = reader.real32();
    }
    return result;
}

void validate_lists(const std::vector<std::vector<std::size_t>>& lists, std::size_t count, std::size_t clusters) {
    require(lists.size() == clusters, "Index cache IVF list count does not match");
    std::vector<bool> seen(count, false);
    std::size_t total = 0;
    for (const auto& list : lists) {
        for (const auto id : list) {
            require(id < count && !seen[id], "Invalid or duplicate ID in cached IVF lists");
            seen[id] = true;
            ++total;
        }
    }
    require(total == count, "Cached IVF lists omit database IDs");
}

std::vector<std::vector<std::size_t>> read_lists(index_io::Reader& reader, std::size_t count, std::size_t clusters) {
    require(reader.u64() == clusters && clusters <= reader.remaining() / 8 && count <= reader.remaining() / 8, "Invalid or truncated IVF lists in index cache");
    std::vector<std::vector<std::size_t>> lists(clusters);
    std::size_t total = 0;
    for (auto& list : lists) {
        const auto length = reader.size(std::min<std::uint64_t>(count - total, reader.remaining() / 8));
        require(length <= reader.remaining() / 8, "Truncated IVF IDs in index cache");
        list.resize(length);
        for (auto& id : list) id = reader.size(count - 1);
        total += length;
    }
    validate_lists(lists, count, clusters);
    return lists;
}

void write_lists(index_io::Writer& writer, const std::vector<std::vector<std::size_t>>& lists) {
    writer.u64(lists.size());
    for (const auto& list : lists) {
        writer.u64(list.size());
        for (const auto id : list) writer.u64(id);
    }
}

void validate_ivf(const CachedIndex& index, const IndexCacheConfig& config, std::size_t count, std::size_t dimensions) {
    validate_matrix(index.ivf_centers, static_cast<std::size_t>(config.kclusters), dimensions);
    validate_lists(index.inverted_lists, count, static_cast<std::size_t>(config.kclusters));
    if (config.method != "ivfpq") return;
    require(index.pq_codebooks.size() == static_cast<std::size_t>(config.pq_subspaces), "Wrong number of cached PQ codebooks");
    for (const auto& book : index.pq_codebooks) {
        validate_matrix(book, std::size_t{1} << config.nbits, dimensions / config.pq_subspaces);
    }
    require(index.pq_codes.size() == count && index.pq_codes.subquantizers() == static_cast<std::size_t>(config.pq_subspaces) && index.pq_codes.nbits() == config.nbits, "Cached PQ dimensions do not match");
}

} // namespace

std::string index_cache_key(const IndexCacheConfig& config, const cv::Mat& vocabulary,
    const std::vector<std::string>& database_ids, const std::vector<std::vector<double>>& database) {
    require(!database.empty() && database_ids.size() == database.size(), "Index cache IDs and vectors must correspond");
    const auto dimensions = database.front().size();
    validate_context(config, database.size(), dimensions);
    require(vocabulary.type() == CV_32F && !vocabulary.empty() && vocabulary.rows == static_cast<int>(dimensions) && cv::checkRange(vocabulary), "Invalid vocabulary for index cache fingerprint");
    FingerprintBuffer buffer;
    std::ostream output(&buffer);
    index_io::Writer writer(output);
    writer.u64(format_version);
    write_config(writer, config);
    write_matrix(writer, vocabulary);
    writer.u64(database.size());
    writer.u64(dimensions);
    for (std::size_t i = 0; i < database.size(); ++i) {
        require(!database_ids[i].empty() && database[i].size() == dimensions, "Invalid database IDs or vector dimensions for index cache");
        writer.text(database_ids[i]);
        for (const auto value : database[i]) {
            require(std::isfinite(value), "Non-finite database vector for index cache");
            writer.real(value);
        }
    }
    std::ostringstream key;
    key.imbue(std::locale::classic());
    key << std::hex << std::setfill('0') << std::setw(16) << buffer.value;
    return key.str();
}

std::optional<CachedIndex> load_index_cache(const std::filesystem::path& file,
    const std::string& key, const IndexCacheConfig& config, std::size_t database_size, std::size_t dimensions) {
    validate_context(config, database_size, dimensions);
    if (!std::filesystem::exists(file)) return std::nullopt;
    std::ifstream input(file, std::ios::binary);
    require(input.is_open(), "Cannot open index cache");
    const auto length = std::filesystem::file_size(file);
    require(length >= magic.size() + 8, "Truncated index cache header");
    // Check integrity before using serialized sizes for allocations.
    const auto checksum = file_checksum(input, length - 8);
    index_io::Reader checksum_reader(input);
    require(checksum_reader.u64() == checksum, "Index cache checksum mismatch");
    input.seekg(0);
    index_io::Reader reader(input);
    std::array<std::uint8_t, 8> actual_magic{};
    reader.bytes(actual_magic);
    require(actual_magic == magic && reader.u64() == format_version, "Unsupported index cache format/version");
    require(reader.text(256) == key && reader.text(4096) == config_bytes(config), "Index cache key or construction settings do not match");
    require(reader.u64() == database_size && reader.u64() == dimensions, "Index cache database size/dimension does not match");

    CachedIndex index;
    if (config.method == "lsh") {
        index.lsh = LSH::load(reader, config.k, config.L, config.w, static_cast<int>(dimensions), database_size);
    } else if (config.method == "hypercube") {
        index.hypercube = Hypercube::load(reader, config.kproj, config.w, static_cast<int>(dimensions), database_size);
    } else {
        index.ivf_centers = read_matrix(reader, static_cast<std::size_t>(config.kclusters), dimensions);
        index.inverted_lists = read_lists(reader, database_size, static_cast<std::size_t>(config.kclusters));
        if (config.method == "ivfpq") {
            require(reader.u64() == static_cast<std::size_t>(config.pq_subspaces), "Wrong cached PQ codebook count");
            for (int m = 0; m < config.pq_subspaces; ++m) {
                index.pq_codebooks.push_back(read_matrix(reader, std::size_t{1} << config.nbits, dimensions / config.pq_subspaces));
            }
            index.pq_codes = PqCodes::load(reader, database_size, static_cast<std::size_t>(config.pq_subspaces), config.nbits);
        }
        validate_ivf(index, config, database_size, dimensions);
    }
    require(reader.remaining() == 8 && reader.u64() == checksum && reader.remaining() == 0, "Unexpected trailing data in index cache");
    return index;
}

void save_index_cache(const std::filesystem::path& file,
    const std::string& key, const IndexCacheConfig& config, std::size_t database_size,
    std::size_t dimensions, const CachedIndex& index) {
    validate_context(config, database_size, dimensions);
    require(!key.empty() && key.size() <= 256, "Invalid index cache key");
    if (config.method == "lsh") require(bool(index.lsh), "Missing LSH index to cache");
    else if (config.method == "hypercube") require(bool(index.hypercube), "Missing Hypercube index to cache");
    else validate_ivf(index, config, database_size, dimensions);
    if (!file.parent_path().empty()) std::filesystem::create_directories(file.parent_path());
    static std::atomic<std::uint64_t> sequence{0};
    auto temporary = file;
    temporary += ".tmp-" + std::to_string(::getpid()) + "-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + "-" + std::to_string(sequence.fetch_add(1));
    try {
        {
            std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
            require(output.is_open(), "Cannot create index cache temporary file");
            index_io::Writer writer(output);
            writer.bytes(magic);
            writer.u64(format_version);
            writer.text(key);
            writer.text(config_bytes(config));
            writer.u64(database_size);
            writer.u64(dimensions);
            if (config.method == "lsh") index.lsh->save(writer);
            else if (config.method == "hypercube") index.hypercube->save(writer);
            else {
                write_matrix(writer, index.ivf_centers);
                write_lists(writer, index.inverted_lists);
                if (config.method == "ivfpq") {
                    writer.u64(index.pq_codebooks.size());
                    for (const auto& book : index.pq_codebooks) write_matrix(writer, book);
                    index.pq_codes.save(writer);
                }
            }
            output.flush();
            require(bool(output), "Cannot flush index cache");
            output.close();
            require(bool(output), "Cannot close index cache");
        }
        std::ifstream input(temporary, std::ios::binary);
        require(input.is_open(), "Cannot checksum new index cache");
        const auto checksum = file_checksum(input, std::filesystem::file_size(temporary));
        input.close();
        {
            std::ofstream output(temporary, std::ios::binary | std::ios::app);
            require(output.is_open(), "Cannot append index cache checksum");
            index_io::Writer writer(output);
            writer.u64(checksum);
            output.flush();
            require(bool(output), "Cannot flush index cache checksum");
            output.close();
            require(bool(output), "Cannot close index cache checksum");
        }
        std::filesystem::rename(temporary, file);
    } catch (...) {
        std::error_code ignored;
        std::filesystem::remove(temporary, ignored);
        throw;
    }
}

} // namespace image_search
