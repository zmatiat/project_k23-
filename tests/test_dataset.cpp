#include "image_search/dataset.hpp"
#include <cassert>
#include <iostream>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << " <hp_root> <split_file>\n";
        return 1;
    }

    const std::string hp_root    = argv[1];
    const std::string split_file = argv[2];

    image_search::Dataset ds(hp_root, split_file);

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