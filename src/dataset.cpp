#include "image_search/dataset.hpp"
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <algorithm>
#include <cctype> 

namespace image_search {
namespace{
    DatasetType parse_type(const std::string& s) {
        if (s == "train")      return DatasetType::Train;
        if (s == "validation") return DatasetType::Validation;
        if (s == "test")       return DatasetType::Test;
        throw std::runtime_error("Unknown dataset type: " + s);
    }
    //helper function to sort files im2.jpg before im10.jpg 
    bool natural_sort(const std::filesystem::path& a, const std::filesystem::path& b) {
        std::string sa = a.filename().string();
        std::string sb = b.filename().string();
        std::string num_a, num_b;
        for (char c : sa) if (isdigit(c)) num_a += c; else if (!num_a.empty()) break;
        for (char c : sb) if (isdigit(c)) num_b += c; else if (!num_b.empty()) break;
        
        if (num_a.length() != num_b.length()) return num_a.length() < num_b.length();
        return num_a < num_b;
    }
}


Dataset::Dataset(const std::filesystem::path& hpatches_root, const std::filesystem::path& split_file) : Dataset(split_file) {
    for (auto& seq : sequences_) {
        scan_sequence(hpatches_root, seq.name, seq);
    }
}

Dataset::Dataset(const std::filesystem::path& split_file) {
    std::ifstream file(split_file);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open split file: " + split_file.string());
    }
    //each line stored in variable line 
    std::string line; 
    std::size_t line_no = 0; 
    while (std::getline(file, line)) {
        ++line_no;
        std::istringstream iss(line); //convertsline to stream and reads the name and type of each sequence
        std::string name, type_str;
        if (!(iss >> name >> type_str)) {

            if (line.find_first_not_of(" \t\r\n") == std::string::npos) continue;
            throw std::runtime_error(
                "Malformed line " + std::to_string(line_no) + " in " +
                split_file.string() + ": " + line);

        }
           
        
        
        Sequence seq;
        seq.name = name;
        seq.type = parse_type(type_str);
        sequences_.push_back(std::move(seq));
    }
    if (file.bad()) throw std::runtime_error("Cannot read split: " + split_file.string());
} 
    

void Dataset::scan_sequence(const std::filesystem::path& hpatches_root ,
                            const std::string& sequence_name,
                            Sequence& seq) const {
    // Implementation for scanning hpatches
    if (!std::filesystem::exists(hpatches_root)) { //check if root exists
        throw std::runtime_error("Hpatches root does not exist: " + hpatches_root.string());
    }

    if (!std::filesystem::is_directory(hpatches_root)) {//check if root is a directory
    throw std::runtime_error("Not a directory: " + hpatches_root.string());
    }

    std::filesystem::path seq_dir = hpatches_root / sequence_name; //connects paths f.e. /datasets/hpatches and i_castle -> /datasets/hpatches/i_castle
   
    if (!std::filesystem::exists(seq_dir)) { //check if sequence directory exists
        throw std::runtime_error("Sequence directory does not exist: " + seq_dir.string());
    }
    
    for (const auto& entry : std::filesystem::directory_iterator(seq_dir)) {//read every file in dir
        const auto p = entry.path();
        if (p.extension() == ".ppm") {
            seq.images.push_back(p); 
        } else if (p.filename().string().rfind("H_1_", 0) == 0) { //might need to remove? might need for query 
            seq.homographies.push_back(p);
        }
    }

    // Sort the images and homographies 
    std::sort(seq.images.begin(), seq.images.end());
    std::sort(seq.homographies.begin(), seq.homographies.end());
}
    
std::vector<const Sequence*> Dataset::with_type(DatasetType type) const {
    std::vector<const Sequence*> result; 
    for (const auto& seq : sequences_) {
        if (seq.type == type) {
            result.push_back(&seq);
        }
    }
    return result;
}

std::vector<std::filesystem::path> Dataset::get_mirflickr_paths(
    const std::filesystem::path& mir_root, int D) const {
    
    std::vector<std::filesystem::path> all_paths;

    if (!std::filesystem::exists(mir_root)) {
        throw std::runtime_error("MIRFlickr root does not exist: " + mir_root.string());
    }

    // collect all .jpg and .png files in the directory
    for (const auto& entry : std::filesystem::directory_iterator(mir_root)) {
        const auto p = entry.path();
        if (p.extension() == ".jpg" || p.extension() == ".png") {
            all_paths.push_back(p);
        }
    }

    //sort the paths naturally (im2.jpg before im10.jpg)
    std::sort(all_paths.begin(), all_paths.end(), natural_sort);

    // return the first D paths (or all if there are fewer than D)
    if (all_paths.size() > static_cast<size_t>(D)) {
        all_paths.resize(D);
    }

    return all_paths;
}

} // namespace image_search
