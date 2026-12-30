#pragma once
#include <filesystem>
#include <string>
#include <vector>


namespace image_search {

enum class DatasetType {
    Train,
    Validation,
    Test
};

struct Sequence {
    std::string name;  // i_castle for example
    DatasetType type;  
    std::vector<std::filesystem::path> images; // the .ppm images
    std::vector<std::filesystem::path> homographies; //the H_*_ files 
};


class Dataset {
public: 
    // Cached retrieval needs sequence names and splits only.
    explicit Dataset(const std::filesystem::path& split_file);
    Dataset(const std::filesystem::path& hpatches_root,
            const std::filesystem::path& split_file);

    const std::vector<Sequence>& all() const { return sequences_; }

    std::vector<const Sequence*> with_type(DatasetType type) const;
    std::vector<std::filesystem::path> get_mirflickr_paths(const std::filesystem::path& mir_root, int D) const;
//reads the split.txt and scans hpatches 
//returns a vector of sequences
//returns everything that belongs to the given dataset type 
private: 
    void scan_sequence(const std::filesystem::path& hpatches_root,
                       const std::string& sequence_name,
                       Sequence& seq) const;

    std::vector<Sequence> sequences_;
};

} // namespace image_search



