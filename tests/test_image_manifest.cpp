
#include "image_search/image_manifest.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace image_search;

void check(bool value, const std::string& message) {
    if (!value) {
        throw std::runtime_error(message);
    }
}

std::vector<std::string> split_tabs(
    const std::string& line
) {
    std::istringstream in(line);
    std::vector<std::string> fields;
    std::string field;

    while (std::getline(in, field, '\t')) {
        fields.push_back(field);
    }

    return fields;
}

int main() {
    try {
        ImageManifest manifest;

        // Artificial image metadata for testing.
        manifest.add_image(
            "v_bird/1", "sample/1.ppm", 640, 480, 100
        );
        manifest.add_image(
            "v_bird/2", "sample/2.ppm", 640, 480, 80
        );
        manifest.add_image(
            "v_bird/3", "sample/3.ppm", 640, 480, 0
        );

        // TEST 1: Correct feature offsets.
        check(manifest.rows()[0].start == 0,
              "Wrong first start");

        check(manifest.rows()[1].start == 100,
              "Wrong second start");

        check(manifest.rows()[2].start == 180,
              "Wrong third start");

        // TEST 2: Duplicate IDs must be rejected.
        bool duplicate_rejected = false;

        try {
            manifest.add_image(
                "v_bird/1", "sample/1.ppm", 640, 480, 7
            );
        } catch (const std::invalid_argument&) {
            duplicate_rejected = true;
        }

        check(duplicate_rejected,
              "Duplicate ID was not rejected");

        // TEST 3: Write images.tsv.
        const auto dir =
            std::filesystem::temp_directory_path()
            / "test_image_manifest";

        manifest.save(dir);

        std::ifstream in(dir / "images.tsv");

        check(static_cast<bool>(in),
              "images.tsv was not created");

        // TEST 4: Validate all written records.
        std::string line;

        for (int i = 0; i < 3; ++i) {
            check(static_cast<bool>(std::getline(in, line)),
                  "Missing TSV row");

            const auto fields = split_tabs(line);

            check(fields.size() == 6,
                  "TSV must have 6 columns");

            check(fields[0] ==
                  manifest.rows()[i].image_id,
                  "Wrong image ID");

            check(fields[4] ==
                  std::to_string(manifest.rows()[i].start),
                  "Wrong start");

            check(fields[5] ==
                  std::to_string(manifest.rows()[i].m),
                  "Wrong feature count");
        }

        check(!std::getline(in, line),
              "Unexpected extra TSV row");

        std::filesystem::remove(dir / "images.tsv");

        std::cout
            << "test_image_manifest: ALL PASSED\n";

        return 0;

    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
