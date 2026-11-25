#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>
#include <opencv2/core.hpp> 
#include "image_search/ranking.hpp"

namespace image_search {
    namespace index_io { class Writer; class Reader; }
    using PqCode = std::vector<std::uint8_t>;

    // All N*M centroid indices share one packed byte buffer. In particular,
    // nbits < 8 does not waste a whole byte per index or pad individual rows.
    class PqCodes {
    public:
        PqCodes() = default;
        PqCodes(std::size_t count, std::size_t subquantizers, int nbits);

        std::size_t size() const noexcept { return count_; }
        std::size_t subquantizers() const noexcept { return subquantizers_; }
        int nbits() const noexcept { return nbits_; }
        std::size_t storage_bytes() const noexcept { return bytes_.size(); }

        std::uint8_t get(std::size_t index, std::size_t subquantizer) const;
        void set(std::size_t index, std::size_t subquantizer, std::size_t value);
        // Unpack one row for diagnostics/tests; search reads packed codes directly.
        PqCode code(std::size_t index) const;

        // Preserve the packed representation when writing an index cache.
        void save(index_io::Writer& writer) const;
        static PqCodes load(index_io::Reader& reader, std::size_t count,
                            std::size_t subquantizers, int nbits);

    private:
        std::size_t bit_offset(std::size_t index, std::size_t subquantizer) const;
        std::size_t count_ = 0;
        std::size_t subquantizers_ = 0;
        int nbits_ = 0;
        std::vector<std::uint8_t> bytes_;
    };

    // Computes residuals in the supplied buffer. Pass std::move(database) to
    // reuse its storage instead of keeping both raw vectors and residuals.
    std::vector<std::vector<double>> build_ivfpq_residuals(std::vector<std::vector<double>> database, const cv::Mat& ivf_centers, const std::vector<std::vector<std::size_t>>& inverted_lists);

    std::vector<std::vector<double>> split_vectors(const std::vector<double>& vectors, int M);

    std::vector<std::vector<std::vector<double>>> build_pq_subspaces(const std::vector<std::vector<double>>& database, int M);

    std::vector<cv::Mat> train_pq_codebooks(const std::vector<std::vector<std::vector<double>>>& subspaces, int codebook_size, unsigned seed);

    // Train one subspace at a time, without copying the entire residual database.
    std::vector<cv::Mat> train_pq_codebooks(const std::vector<std::vector<double>>& residuals, int M, int codebook_size, unsigned seed);

    PqCode encode_pq_vector(const std::vector<double>& vector, const std::vector<cv::Mat>& codebooks);

    PqCodes encode_pq_database(const std::vector<std::vector<double>>& database, const std::vector<cv::Mat>& codebooks, int nbits = 8);

    double pq_distance(const std::vector<double>& query, std::span<const std::uint8_t> code, const std::vector<cv::Mat>& codebooks);

    std::vector<RankedResult> rank_ivfpq_candidates(const std::vector<double>& query, const PqCodes& database_codes, const std::vector<std::size_t>& candidates, const std::vector<cv::Mat>& codebooks, std::size_t top_k);

    std::vector<RankedResult> ivfpq_search(const std::vector<double>& query, const PqCodes& database_codes, const cv::Mat& ivf_centers, const std::vector<std::vector<std::size_t>>& inverted_lists, const std::vector<cv::Mat>& codebooks, int nprobe, std::size_t top_k);

}
