#pragma once

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <istream>
#include <limits>
#include <ostream>
#include <span>
#include <stdexcept>
#include <string>

// Small binary primitives shared by the index serializers. Integers and IEEE
// floating-point bit patterns use little endian; no pointers or size_t layouts
// are written. Readers check the remaining file length before allocating.
namespace image_search::index_io {

class Writer {
public:
    explicit Writer(std::ostream& output) : output_(output) {}
    void bytes(std::span<const std::uint8_t> data) {
        output_.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
        if (!output_) throw std::runtime_error("Cannot write index cache");
    }
    void u64(std::uint64_t value) {
        std::uint8_t data[8];
        for (unsigned i = 0; i < 8; ++i) data[i] = static_cast<std::uint8_t>(value >> (8 * i));
        bytes(data);
    }
    void i64(std::int64_t value) { u64(std::bit_cast<std::uint64_t>(value)); }
    void real(double value) { u64(std::bit_cast<std::uint64_t>(value)); }
    void real32(float value) {
        const auto bits = std::bit_cast<std::uint32_t>(value);
        std::uint8_t data[4];
        for (unsigned i = 0; i < 4; ++i) data[i] = static_cast<std::uint8_t>(bits >> (8 * i));
        bytes(data);
    }
    void text(const std::string& value) {
        u64(value.size());
        bytes({reinterpret_cast<const std::uint8_t*>(value.data()), value.size()});
    }
private:
    std::ostream& output_;
};

class Reader {
public:
    explicit Reader(std::istream& input) : input_(input) {
        const auto begin = input.tellg();
        input.seekg(0, std::ios::end);
        const auto end = input.tellg();
        input.seekg(begin);
        if (!input || begin < 0 || end < begin) throw std::runtime_error("Cannot read index cache");
        remaining_ = static_cast<std::uint64_t>(end - begin);
    }
    std::uint64_t remaining() const { return remaining_; }
    void bytes(std::span<std::uint8_t> data) {
        if (data.size() > remaining_) throw std::runtime_error("Truncated index cache");
        input_.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size()));
        if (!input_) throw std::runtime_error("Cannot read index cache");
        remaining_ -= data.size();
    }
    std::uint64_t u64() {
        std::uint8_t data[8];
        bytes(data);
        std::uint64_t value = 0;
        for (unsigned i = 0; i < 8; ++i) value |= static_cast<std::uint64_t>(data[i]) << (8 * i);
        return value;
    }
    std::int64_t i64() { return std::bit_cast<std::int64_t>(u64()); }
    double real() {
        const double value = std::bit_cast<double>(u64());
        if (!std::isfinite(value)) throw std::runtime_error("Non-finite value in index cache");
        return value;
    }
    float real32() {
        std::uint8_t data[4];
        bytes(data);
        std::uint32_t value = 0;
        for (unsigned i = 0; i < 4; ++i) value |= static_cast<std::uint32_t>(data[i]) << (8 * i);
        const float result = std::bit_cast<float>(value);
        if (!std::isfinite(result)) throw std::runtime_error("Non-finite value in index cache");
        return result;
    }
    std::size_t size(std::uint64_t maximum) {
        const auto value = u64();
        if (value > maximum || value > std::numeric_limits<std::size_t>::max()) {
            throw std::runtime_error("Invalid size in index cache");
        }
        return static_cast<std::size_t>(value);
    }
    std::string text(std::uint64_t maximum = 1048576) {
        const auto count = size(maximum);
        if (count > remaining_) throw std::runtime_error("Truncated index cache string");
        std::string result(count, '\0');
        bytes({reinterpret_cast<std::uint8_t*>(result.data()), result.size()});
        return result;
    }
private:
    std::istream& input_;
    std::uint64_t remaining_ = 0;
};

} // namespace image_search::index_io
