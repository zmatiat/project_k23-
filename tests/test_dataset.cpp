#include "image_search/dataset.hpp"
#include <cassert>
#include <iostream>

int main() {

    const std::string hp_root = 
        "/datasets/hpatches/hpatches-sequences-release/hpatches-sequences-release";
    const std::string split_file = 
        "/home/zmatiat/project_k23-/data/split.txt";

    image_search::Dataset ds(hp_root, split_file);

    //checking the number of sequences in the dataset and their types
    assert(ds.all().size() == 116);
    assert(ds.with_type(image_search::DatasetType::Train).size() == 70);
    assert(ds.with_type(image_search::DatasetType::Validation).size() == 23);
    assert(ds.with_type(image_search::DatasetType::Test).size() == 23);

    auto train = ds.with_type(image_search::DatasetType::Train);
    assert(!train.empty());
    assert(train[0]->images.size() == 6);

    std::cout << "test_dataset: ALL PASSED\n";
    return 0;
}