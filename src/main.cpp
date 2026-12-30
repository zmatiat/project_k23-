#include <iostream>
#include <string>
#include <vector>
#include <algorithm>
#include <memory>
#include <set>
#include <fstream>
#include <chrono>
#include <utility>
#include <cmath>
#include <stdexcept>
#include <limits>
#include "image_search/evaluation.hpp"
#include "image_search/output.hpp"
#include "image_search/dataset.hpp"
#include "image_search/sift_extract.hpp"
#include "image_search/sift_matching.hpp"
#include "image_search/sift_feature_store.hpp"
#include "image_search/descriptor_pool.hpp"
#include "image_search/kmeans.hpp"
#include "image_search/representation.hpp"
#include "image_search/exact_search.hpp"
#include "image_search/lsh.hpp"
#include "image_search/hypercube.hpp"
#include "image_search/ivfflat.hpp"
#include "image_search/ivfpq.hpp"
#include "image_search/ransac.hpp"
#include "image_search/reranking.hpp"
#include "image_search/homography_evaluation.hpp"
#include "image_search/grouped_evaluation.hpp"
#include "image_search/index_cache.hpp"
#include "image_search/prepare.hpp"
#include "image_search/retrieval.hpp"

int main(int argc, char* argv[]) try {

    // Handle Assignment 3 commands before the Assignment 2 argument parser.
    if (argc > 1 && std::string(argv[1]) == "run") {
        image_search::run_retrieval(image_search::parse_retrieval_options(argc, argv));
        return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "prepare") {
        const auto options = image_search::parse_prepare_options(argc, argv);
        image_search::run_prepare(options);
        return 0;
    }
    
    int D = 0;
    int S = 0;
    int vocab = 0;
    int seed = 0;
    int k =4;
    int L = 5;
    int kproj = 10;
    int M = -1; // -1 means not set, will be set later
    int probes = 10;
    int kclusters = -1; // -1 means not set, will be set to ceil(sqrt(n)) later
    int nprobe = 5;
    int nbits = 8;
    double w = 0.05;
    int C = 50; // Number of candidates before geometric verification.
    double rho = 0.8; // Lowe ratio threshold.
    double tau = 3.0; // Reprojection threshold in pixels.
    int T_max = 2000; // Maximum RANSAC trials, distinct from Hypercube/PQ M.
    double p = 0.99;  // Desired RANSAC confidence.
    int adaptive = 1; // CLI flag: 0 disables adaptation, 1 enables it.

    int method_counter = 0;

    std::string set;
    std::string method;
    std::string hp;
    std::string mir;
    std::string o;
    std::string split;
    std::string cache_directory;
    std::string index_cache_directory;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-D" && i + 1 < argc) {
            D = std::stoi(argv[++i]);
        }else if (arg == "-S" && i + 1 < argc) {
            S = std::stoi(argv[++i]);
        }else if (arg == "-vocab" && i + 1 < argc) {
            vocab = std::stoi(argv[++i]);
        }else if (arg == "-seed" && i + 1 < argc) {
            seed = std::stoi(argv[++i]);
        }else if (arg == "-hp" && i + 1 < argc) {
            hp = argv[++i];
        }else if (arg == "-mir" && i + 1 < argc) {
            mir = argv[++i];
        } else if (arg == "-set" && i + 1 < argc) {
            set = argv[++i];
        }else if (arg == "-o" && i + 1 < argc) {
            o = argv[++i];
        } else if (arg == "-split" && i + 1 < argc) {
            split = argv[++i];
        } else if (arg == "-exact") {
            method_counter++;
            method = "exact";
        } else if (arg == "-lsh") {
            method = "lsh";
            method_counter++;
        }else if (arg == "-k" && i + 1 < argc) {
            k = std::stoi(argv[++i]);
        } else if (arg == "-L" && i + 1 < argc) {
            L = std::stoi(argv[++i]);
        } else if (arg == "-w" && i + 1 < argc) {
            w = std::stod(argv[++i]);
        } else if (arg == "-hypercube") {
            method = "hypercube";
            method_counter++;
        }else if (arg == "-kproj" && i + 1 < argc) {
            kproj = std::stoi(argv[++i]);
        } else if (arg == "-M" && i + 1 < argc) {
            M = std::stoi(argv[++i]);
        } else if (arg == "-probes" && i + 1 < argc) {
            probes = std::stoi(argv[++i]);
        }else if (arg == "-ivfflat") {
            method = "ivfflat";
            method_counter++;
        }else if (arg == "-kclusters" && i + 1 < argc) {
            kclusters = std::stoi(argv[++i]);
        } else if (arg == "-nprobe" && i + 1 < argc) {
            nprobe = std::stoi(argv[++i]);
        } else if (arg == "-ivfpq") {
            method = "ivfpq";
            method_counter++;
        }else if (arg == "-nbits" && i + 1 < argc) {
            nbits = std::stoi(argv[++i]);
        }else if (arg == "-cache") {
            if (i + 1 >= argc || std::string(argv[i + 1]).empty() ||
                std::string(argv[i + 1]).starts_with("-")) {
                std::cerr << "Error: -cache requires a directory path.\n";
                return 1;
            }
            cache_directory = argv[++i];
        }else if (arg == "-index-cache") {
            if (i + 1 >= argc || std::string(argv[i + 1]).empty() ||
                std::string(argv[i + 1]).starts_with("-")) {
                std::cerr << "Error: -index-cache requires a directory path.\n";
                return 1;
            }
            index_cache_directory = argv[++i];
        }else if (arg == "-C" || arg == "-rho" || arg == "-tau" || arg == "-T" || arg == "-p" || arg == "-adaptive") {
            if (i + 1 >= argc) {
                std::cerr << "Error: Missing value for " << arg << ".\n";
                return 1;
            }
            const std::string value = argv[++i];
            try {
                // Reject malformed values such as "20abc" or "2.5" for -T.
                std::size_t consumed = 0;
                if (arg == "-C" || arg == "-T" || arg == "-adaptive") {
                    const int parsed = std::stoi(value, &consumed);
                    if (arg == "-C") C = parsed;
                    else if (arg == "-T") T_max = parsed;
                    else adaptive = parsed;
                } else {
                    const double parsed = std::stod(value, &consumed);
                    if (arg == "-rho") rho = parsed;
                    else if (arg == "-tau") tau = parsed;
                    else p = parsed;
                }
                if (consumed != value.size()) {
                    throw std::invalid_argument("Unexpected characters");
                }
            } catch (const std::exception&) {
                std::cerr << "Error: Invalid numeric value for " << arg << ": " << value << ".\n";
                return 1;
            }
        }else {
            std::cerr << "Error: Unknown argument " << arg << "\n";
            return 1;
        }
    }

    // Validate verification parameters before loading or processing any data.
    if (C < 10) {
        std::cerr << "Error: -C must be at least 10.\n";
        return 1;
    }

    if (!std::isfinite(rho) || rho <= 0.0 || rho >= 1.0) {
        std::cerr << "Error: -rho must be finite and strictly between 0 and 1.\n";
        return 1;
    }
    if (!std::isfinite(tau) || tau <= 0.0) {
        std::cerr << "Error: -tau must be finite and positive.\n";
        return 1;
    }
    if (T_max <= 0) {
        std::cerr << "Error: -T must be a positive integer.\n";
        return 1;
    }
    if (!std::isfinite(p) || p <= 0.0 || p >= 1.0) {
        std::cerr << "Error: -p must be finite and strictly between 0 and 1.\n";
        return 1;
    }
    if (adaptive != 0 && adaptive != 1) {
        std::cerr << "Error: -adaptive must be 0 or 1.\n";
        return 1;
    }

    if (set != "validation" && set != "test") {
        std::cerr << "Error: -set must be validation or test.\n";
        return 1;
    }

    if (method_counter != 1) {
        std::cerr << "Error: Exactly one method must be selected (-exact, -lsh, -hypercube, -ivfflat, -ivfpq).\n"; 
        return 1;
    }

    if (M == -1) {
        if (method == "hypercube") {
            M = 500; 
        } else if (method == "ivfpq") {
            M = 16;
        } 
    }

    if (hp.empty() || split.empty()) {
        std::cerr << "Error: -hp and -split are required. \n";
        return 1;
    }

    // Load HPatches dataset
    image_search::Dataset dataset(hp, split);
    image_search::SiftFeatureStore feature_store(cache_directory);
    const auto hpatches_id = [&hp](const std::filesystem::path& path) {
        auto relative = std::filesystem::relative(path, hp);
        relative.replace_extension();
        return "hpatches/" + relative.generic_string();
    };

    // Get training sequences
    auto training_sequences = dataset.with_type(image_search::DatasetType::Train);
    std::cout << "Training sequences loaded: " << training_sequences.size() << '\n'; 

    if (training_sequences.empty()) {
        std::cerr << "Error: No training sequences found in the dataset.\n";
        return 1;
    }

    // Validate training parameters
    if (S <= 0 || vocab <= 0) {
        std::cerr << "Error: S and vocab must be positive.\n";
        return 1;
    }

    //Collect SIFT descriptors from training images
    std::cout << "Collecting training descriptors...\n";
    cv::Mat training_descriptors = image_search::collect_descriptors(
        dataset, S, seed, [&](const std::filesystem::path& path) {
            return feature_store.get(path, hpatches_id(path)).features.descriptors;
        });

    std::cout << "Total training descriptors: " << training_descriptors.rows << '\n';
    std::cout << "Descriptor dimensions: " << training_descriptors.cols << '\n';

    // Train visual vocabulary
    std::cout << "Training k-means vocabulary...\n";
    cv::Mat centers = image_search::train_kmeans(training_descriptors, vocab, seed, 30);

    std::cout << "Vocabulary centers: " << centers.rows << '\n';
    std::cout << "Center dimensions: " << centers.cols << '\n';

    // Select validation or test dayaset
    image_search::DatasetType evaluation_type;
    if (set == "validation") {
        evaluation_type = image_search::DatasetType::Validation;
    } else {
        evaluation_type = image_search::DatasetType::Test;
    }

    // Get sequences for the selected set
    auto evaluation_sequences = dataset.with_type(evaluation_type);

    if (evaluation_sequences.empty()) {
        std::cerr << "Error: No validation sequences found.\n";
        return 1;
    }

    std::cout << "Evaluation set: " << set << '\n';
    std::cout << "Evaluation sequences: " << evaluation_sequences.size() << '\n';


    // Remaining images (I2 to I6) are the database
    std::vector<std::vector<double>> database_vectors;
    std::vector<std::filesystem::path> database_paths;
    // Keep identical indices across paths, BoVW vectors and local features.
    // database_features[i] belongs to database_paths[i].
    std::vector<image_search::SiftFeatures> database_features;

    for (const auto* query_sequence : evaluation_sequences) {
        if (query_sequence->images.size() != 6) {
            std::cerr << "Error: Expected 6 images in sequence. " << query_sequence->name << '\n';
            return 1;
        }

        for (size_t i = 1; i < query_sequence->images.size(); ++i) {
            auto features = feature_store.get(query_sequence->images[i],
                hpatches_id(query_sequence->images[i])).features;
            auto image_vector = image_search::compute_bovw_from_descriptors(
                features.descriptors, centers);
            database_vectors.push_back(std::move(image_vector));
            database_paths.push_back(query_sequence->images[i]);
            database_features.push_back(std::move(features));
        }
    }

    // Add MIRFlickr distractor image
    if (D < 0 || D > 25000) {
        std::cerr << "Error: Invalid D value.\n";
        return 1;
    }

    if (D > 0) {
        if (mir.empty()) {
            std::cerr << "Error: MIRFlickr path is required.\n";
            return 1;
        }
        
        //use the dataset class to get the paths of the MIRFlickr images
        std::vector<std::filesystem::path> mir_paths = dataset.get_mirflickr_paths(mir, 25000);
        
        int mir_count = 0;
        for (const auto& image_path : mir_paths) {
            if (mir_count >= D) break;

            auto features = feature_store.get(image_path,
                "mirflickr/" + image_path.filename().generic_string()).features;

            // Skip images without SIFT descriptors
            if (features.descriptors.empty()) {
                continue;
            }

            auto image_vector = image_search::compute_bovw_from_descriptors(
                features.descriptors, centers);
            database_vectors.push_back(std::move(image_vector));
            database_paths.push_back(image_path);
            database_features.push_back(std::move(features));
            ++mir_count;
        }
        
        if (mir_count < D) {
            std::cerr << "Warning: Could only collect " << mir_count << " valid MIRFlickr images.\n";
        }
        std::cout << "MIRFlickr images added: " << mir_count << '\n';
    }

    std::cout << "Database images: " << database_vectors.size() << '\n';

    // Index loading/building is preprocessing, outside the query timers.
    image_search::IndexCacheConfig index_config{
        method, static_cast<unsigned>(seed), k, L, w, kproj, kclusters, M, nbits
    };
    image_search::CachedIndex search_index;
    bool index_cache_hit = false;
    std::string index_key;
    std::filesystem::path index_cache_file;
    if (!index_cache_directory.empty() && method != "exact") {
        std::vector<std::string> database_ids;
        database_ids.reserve(database_paths.size());
        for (const auto& path : database_paths) {
            database_ids.push_back(path.extension() == ".ppm"
                ? hpatches_id(path) : "mirflickr/" + path.filename().string());
        }
        index_key = image_search::index_cache_key(index_config, centers, database_ids, database_vectors);
        index_cache_file = std::filesystem::path(index_cache_directory) / (method + "-" + index_key + ".idx");
        auto restored = image_search::load_index_cache(index_cache_file, index_key, index_config,
            database_vectors.size(), static_cast<std::size_t>(centers.rows));
        if (restored) {
            search_index = std::move(*restored);
            index_cache_hit = true;
        }
        std::cout << "Index cache: " << (index_cache_hit ? "hit" : "miss") << '\n';
        std::cout << "Index cache file: " << index_cache_file.string() << '\n';
    } else {
        std::cout << "Index cache: " << (method == "exact" ? "not applicable (exact)" : "disabled") << '\n';
    }
    auto& lsh_index = search_index.lsh;
    auto& hypercube_index = search_index.hypercube;
    auto& ivf_centers = search_index.ivf_centers;
    auto& ivf_lists = search_index.inverted_lists;
    auto& ivfpq_codebooks = search_index.pq_codebooks;
    auto& ivfpq_database_codes = search_index.pq_codes;

    if (method == "lsh") {
        if (database_vectors.empty() || k <= 0 || L <= 0 || !std::isfinite(w) || w <= 0.0) {
            std::cerr << "Error: Invalid LSH parameters.\n";
            return 1;
        }
        if (!index_cache_hit) {
            int dims = static_cast<int>(database_vectors[0].size());
            int num_vectors = static_cast<int>(database_vectors.size());
            lsh_index = std::make_unique<image_search::LSH>(k, L, w, dims, num_vectors, static_cast<unsigned int>(seed));
            lsh_index->build(database_vectors);
            std::cout << "LSH index built successfully.\n";
        }
    }

    if (method == "hypercube") {
        if (database_vectors.empty() || kproj <= 0 || kproj >= 31 || !std::isfinite(w) || w <= 0.0 || M <= 0 || probes <= 0) {
            std::cerr << "Error: Invalid Hypercube parameters.\n";
            return 1;
        }
        if (!index_cache_hit) {
            int dims = static_cast<int>(database_vectors[0].size());
            hypercube_index = std::make_unique<image_search::Hypercube>(kproj, w, dims, static_cast<unsigned int>(seed));
            hypercube_index->build(database_vectors);
            std::cout << "Hypercube index built successfully.\n";
        }
    }

    if (method == "ivfflat") {
        if (database_vectors.empty() || kclusters <= 0 || kclusters > static_cast<int>(database_vectors.size()) || nprobe <= 0 || nprobe > kclusters) {
            std::cerr << "Error: Invalid IVFFlat parameters.\n";
            return 1;
        }
        if (!index_cache_hit) {
            ivf_centers = image_search::build_ivfflat_centers(database_vectors, kclusters, static_cast<unsigned int>(seed));
            ivf_lists = image_search::build_inverted_lists(database_vectors, ivf_centers);
            std::cout << "IVFFlat index built successfully.\n";
        }
        std::cout << "IVFFlat clusters: " << ivf_centers.rows << '\n';
    }

    if (method == "ivfpq") {
        if (database_vectors.empty() || database_vectors[0].empty() || kclusters <= 0 || kclusters > static_cast<int>(database_vectors.size()) || nprobe <= 0 || nprobe > kclusters || M <= 0 || database_vectors[0].size() % M != 0 || nbits <= 0 || nbits > 8) {
            std::cerr << "Error: Invalid IVFPQ parameters.\n";
            return 1;
        }
        const int codebook_size = 1 << nbits;
        if (codebook_size > static_cast<int>(database_vectors.size())) {
            std::cerr << "Error: PQ codebook size exceeds database size.\n";
            return 1;
        }
        const auto raw_bovw_bytes = database_vectors.size() * database_vectors[0].size() * sizeof(double);
        if (!index_cache_hit) {
            ivf_centers = image_search::build_ivfflat_centers(database_vectors, kclusters, static_cast<unsigned int>(seed));
            ivf_lists = image_search::build_inverted_lists(database_vectors, ivf_centers);
            // Reuse the raw BoVW buffer for residuals; train one subspace at a time.
            auto residuals = image_search::build_ivfpq_residuals(std::move(database_vectors), ivf_centers, ivf_lists);
            ivfpq_codebooks = image_search::train_pq_codebooks(residuals, M, codebook_size, static_cast<unsigned int>(seed));
            ivfpq_database_codes = image_search::encode_pq_database(residuals, ivfpq_codebooks, nbits);
            std::cout << "IVFPQ index built successfully.\n";
        }
        // Release raw vectors on cache hits as well, preserving PQ memory savings.
        std::vector<std::vector<double>>().swap(database_vectors);
        std::cout << "IVFPQ clusters: " << ivf_centers.rows << '\n';
        std::cout << "PQ  subspaces: " << M << '\n';
        std::cout << "PQ codebook size: " << codebook_size << '\n';
        // Payload comparison only: excludes IDs, centroids/codebooks and SIFT.
        std::cout << "IVFPQ raw BoVW payload bytes: " << raw_bovw_bytes << '\n';
        std::cout << "IVFPQ packed code bytes: " << ivfpq_database_codes.storage_bytes() << '\n';
        std::cout << "IVFPQ retained raw BoVW vectors: " << database_vectors.size() << '\n';
    }

    if (!index_cache_file.empty() && !index_cache_hit) {
        image_search::save_index_cache(index_cache_file, index_key, index_config,
            database_paths.size(), static_cast<std::size_t>(centers.rows), search_index);
    }

    // open output file
    std::ofstream out_file(o);
    if (!out_file.is_open()) {
        std::cerr << "Error: Could not open output file " << o << "\n";
        return 1;
    }

    // Write the selected method name at the beginning of the output file
    if (method == "exact") {
        out_file << "Exact Search\n";
    } else if (method == "lsh") {
        out_file << "LSH\n";
    } else if (method == "hypercube") {
        out_file << "Hypercube\n";
    } else if (method == "ivfflat") {
        out_file << "IVFFlat\n";
    } else if (method == "ivfpq") {
        out_file << "IVFPQ\n";
    }

    double total_recall5 = 0.0;
    double total_recall10 = 0.0;
    double total_ap10 = 0.0;
    double total_after_recall5 = 0.0;
    double total_after_recall10 = 0.0;
    double total_after_ap10 = 0.0;
    double total_matches_recall5 = 0.0;
    double total_matches_recall10 = 0.0;
    double total_matches_ap10 = 0.0;
    double total_time_ms = 0.0;
    double total_matching_time_ms = 0.0;
    double total_verification_time_ms = 0.0;
    int query_count = 0;
    int queries_with_fewer_than_C = 0;
    image_search::HomographyMetrics homography_metrics;
    image_search::GroupedEvaluationTotals grouped_metrics;

    // for every query sequence in the evaluation set
    for (const auto* query_sequence : evaluation_sequences) {
        auto& query_group = image_search::select_evaluation_group(
            grouped_metrics, query_sequence->name);

        // Load or extract once, outside retrieval/verification timing. The same
        // query_features will also be used to match the retrieved candidates.
        auto query_entry = feature_store.get(query_sequence->images[0],
            hpatches_id(query_sequence->images[0]));
        const auto& query_features = query_entry.features;
        auto query_vector = image_search::compute_bovw_from_descriptors(
            query_features.descriptors, centers);

        //find ground truth relevant indices for the query sequence
        std::vector<std::size_t> relevant_indices;
        for (size_t i = 1; i < query_sequence->images.size(); ++i) {
        
            auto it = std::find(database_paths.begin(), database_paths.end(), query_sequence->images[i]);
            if (it != database_paths.end()) {
                relevant_indices.push_back(std::distance(database_paths.begin(), it));
            }
        }

        // time the search
        auto start = std::chrono::steady_clock::now();
        
        std::vector<std::size_t> ranked_indices; // Collect up to C candidates.

        if (method == "exact") {
            auto results = image_search::exact_search(query_vector, database_vectors, C);
            for (const auto& r : results) ranked_indices.push_back(r.index);
        } 
        else if (method == "lsh") {
            auto results = lsh_index->search(query_vector, database_vectors, C);
            for (const auto& r : results) ranked_indices.push_back(r.first); // LSH returns a pair of (index, distance)
        } 
        else if (method == "hypercube") {
            auto results = hypercube_index->search(query_vector, database_vectors, M, probes, C);
            for (const auto& r : results) ranked_indices.push_back(r.first);
        } 
        else if (method == "ivfflat") {
            auto results = image_search::ivfflat_search(query_vector, database_vectors, ivf_centers, ivf_lists, nprobe, C);
            for (const auto& r : results) ranked_indices.push_back(r.index);
        } 
        else if (method == "ivfpq") {
            auto results = image_search::ivfpq_search(query_vector, ivfpq_database_codes, ivf_centers, ivf_lists, ivfpq_codebooks, nprobe, C);
            for (const auto& r : results) ranked_indices.push_back(r.index);
        }

        auto end = std::chrono::steady_clock::now();
        std::chrono::duration<double, std::milli> elapsed = end - start;
        total_time_ms += elapsed.count();

        // Match only the returned candidates, in their original retrieval order.
        // Keep each database index beside its matches for the RANSAC stage.
        struct CandidateMatches {
            std::size_t database_index;
            std::vector<image_search::PointMatch> matches;
            image_search::RansacResult verification{};
        };

        const auto matching_start = std::chrono::steady_clock::now();
        std::vector<CandidateMatches> matched_candidates;
        matched_candidates.reserve(ranked_indices.size());

        for (std::size_t idx : ranked_indices) {
            matched_candidates.push_back({idx, image_search::match_sift(query_features, database_features.at(idx), rho)});
        }
        const auto matching_end = std::chrono::steady_clock::now();
        const double matching_time_ms = std::chrono::duration<double, std::milli>(matching_end - matching_start).count();
        total_matching_time_ms += matching_time_ms;

        // Estimate a homography for each candidate.
        // RANSAC returns failure  when fewer than four matches are available.
        for (auto& candidate : matched_candidates) {
            candidate.verification = image_search::run_ransac(candidate.matches, tau, T_max, p, adaptive == 1, static_cast<unsigned int>(seed));
        }

        std::vector<image_search::CandidateResult> reranked_candidates;
        reranked_candidates.reserve(matched_candidates.size());

        for (std::size_t rank = 0; rank < matched_candidates.size(); ++rank) {
            const auto& candidate = matched_candidates[rank];
            const auto& verification = candidate.verification;

            reranked_candidates.push_back({static_cast<int>(candidate.database_index), static_cast<int>(rank), static_cast<int>(candidate.matches.size()), verification.success ? verification.inliers_count : 0, verification.success ? verification.median_error : std::numeric_limits<double>::infinity(), verification.success});
        }

        // Sort by inliers, then median error, then original retrieval rank.
        image_search::sort_candidates(reranked_candidates);

        // Include matching, RANSAC and reranking, excluding feature loading,
        // metric computation and output. matching_start begins verification.
        const auto verification_end = std::chrono::steady_clock::now();
        const double verification_time_ms = std::chrono::duration<double, std::milli>(verification_end - matching_start).count();
        total_verification_time_ms += verification_time_ms;

        // Independent copy of the same candidates.
        auto matches_ranked_candidates = reranked_candidates;

        image_search::sort_candidates_by_matches(matches_ranked_candidates);

        // Ground truth is used only after estimation/ranking, outside timed
        // verification. Evaluate all retrieved relevant pairs, not only Top-10.
        // Unretrieved and failed pairs still count in both rate denominators.
        for (std::size_t i = 1; i < query_sequence->images.size(); ++i) {
            const auto candidate = std::find_if(
                matched_candidates.begin(), matched_candidates.end(),
                [&](const auto& item) {
                    return database_paths.at(item.database_index) == query_sequence->images[i];
                });
            if (candidate == matched_candidates.end() || !candidate->verification.success) {
                homography_metrics.add_pair(std::nullopt);
                query_group.homography.add_pair(std::nullopt);
                continue;
            }
            const auto gt_path = query_sequence->images[0].parent_path() /
                ("H_1_" + query_sequence->images[i].stem().string());
            const auto gt_filename = gt_path.string();
            const auto ground_truth = image_search::read_ground_truth_homography(gt_filename.c_str());
            if (!ground_truth) {
                throw std::runtime_error("Missing or invalid HPatches ground truth: " + gt_filename);
            }
            const auto corner_error = image_search::evaluate_homography(
                candidate->verification.H, candidate->verification.inliers_count,
                *ground_truth, query_entry.image_size);
            homography_metrics.add_pair(corner_error);
            query_group.homography.add_pair(corner_error);
        }

        // Evaluation needs database indices, not positions in the Top-C list.
        // Preserve the original ranked_indices for the Before metrics.
        std::vector<std::size_t> after_ranked_indices;
        after_ranked_indices.reserve(reranked_candidates.size());
        for (const auto& candidate : reranked_candidates) {
            after_ranked_indices.push_back(static_cast<std::size_t>(candidate.image_id));
        }
        
        // Database indices in match-count ranking order.
        std::vector<std::size_t> matches_ranked_indices;
        matches_ranked_indices.reserve(matches_ranked_candidates.size());

        for (const auto& candidate : matches_ranked_candidates) {
            matches_ranked_indices.push_back(static_cast<std::size_t>(candidate.image_id));
        }

        // Count queries that returned fewer than C results
        if (ranked_indices.size() < static_cast<std::size_t>(C)) {
            ++queries_with_fewer_than_C;
        }

        std::cout << "Query: " << query_sequence->name << " | Candidates: " << ranked_indices.size() << " / " << C << "\n";

        // compute recall@5, recall@10, and AP@10 for the query
        double r5 = image_search::recall_at_k(ranked_indices, relevant_indices, 5);
        double r10 = image_search::recall_at_k(ranked_indices, relevant_indices, 10);
        
        // for AP@10, we need to compute precision at each relevant retrieved item and average them
        double ap10 = image_search::precision_at_k(ranked_indices, relevant_indices, 10);

        // The same five relevant images are used before and after reranking.
        // Short lists still use all five relevant images as the denominator.
        const double after_r5 = image_search::recall_at_k(after_ranked_indices, relevant_indices, 5);
        const double after_r10 = image_search::recall_at_k(after_ranked_indices, relevant_indices, 10);
        const double after_ap10 = image_search::precision_at_k(after_ranked_indices, relevant_indices, 10);
        const double matches_r5 = image_search::recall_at_k(matches_ranked_indices, relevant_indices, 5);
        const double matches_r10 = image_search::recall_at_k(matches_ranked_indices, relevant_indices, 10);
        const double matches_ap10 = image_search::precision_at_k(matches_ranked_indices, relevant_indices, 10);

        image_search::print_retrieval_metrics(std::cout, "Matches", matches_r5, matches_r10, matches_ap10);

        total_recall5 += r5;
        total_recall10 += r10;
        total_ap10 += ap10;
        total_matches_recall5 += matches_r5;
        total_matches_recall10 += matches_r10;
        total_matches_ap10 += matches_ap10;
        total_after_recall5 += after_r5;
        total_after_recall10 += after_r10;
        total_after_ap10 += after_ap10;
        query_count++;

        // Reuse the already computed results; grouping requires no additional
        // retrieval, matching, RANSAC or access to ground truth.
        image_search::accumulate_query_metrics(query_group, {
            {r5, r10, ap10},
            {matches_r5, matches_r10, matches_ap10},
            {after_r5, after_r10, after_ap10},
            elapsed.count(), matching_time_ms, verification_time_ms,
            ranked_indices.size() < static_cast<std::size_t>(C)
        });

        // prepare the IDs for the output
        std::vector<std::string> ranked_ids;

        for (std::size_t idx : ranked_indices) {
            std::string seq_name = database_paths[idx].parent_path().filename().string();
            std::string filename = database_paths[idx].filename().string();
            
            // if its ppm then its hpatches , otherwise its mirflickr, so we need to add the sequence name for hpatches
            if (database_paths[idx].extension() == ".ppm") {
                std::string image_number = database_paths[idx].stem().string();
                ranked_ids.push_back(seq_name + "/" + image_number);
            } else {
                ranked_ids.push_back(filename);
            }
        }

        // Report matching and geometric verification results.
        for (std::size_t rank = 0; rank < matched_candidates.size(); ++rank) {
            const auto& candidate = matched_candidates[rank];
            const auto& verification = candidate.verification;
            std::cout << " Candidate " << ranked_ids[rank] << " | Matches: " << candidate.matches.size() << " | Inliers: " << (verification.success ? verification.inliers_count : 0) << " | Median Error: ";
            
            if (verification.success) {
                std::cout << verification.median_error;
            } else {
                std::cout << "N/A";
            }
            std::cout << "\n";
        }
        std::cout << "  Matching time: " << matching_time_ms << " ms\n";

        std::cout << "  Top-10 after geometric reranking:\n";

        const std::size_t limit = std::min(reranked_candidates.size(), std::size_t{10});

        for (std::size_t rank = 0; rank < limit; ++rank) {
            const auto& candidate = reranked_candidates[rank];
            
            // ranked_ids remains in the original retrieval order.
            const auto& image_id = ranked_ids.at(static_cast<std::size_t>(candidate.initial_rank));
            
            std::cout << "   After-Rank-" << (rank + 1) << ": " << image_id << " | Inliers: " << candidate.ransac_inliers << '\n';
        }
        
        image_search::print_retrieval_metrics(std::cout, "Before", r5, r10, ap10);
        image_search::print_retrieval_metrics(std::cout, "After", after_r5, after_r10, after_ap10);

        // Record both rankings so the reported metrics can be checked.
        out_file << "Query: " << query_sequence->name << '\n' << "Candidates: " << ranked_indices.size() << '\n';
        for (std::size_t rank = 0; rank < std::min(ranked_ids.size(), std::size_t{10}); ++rank) {
            out_file << "Before-Rank-" << rank + 1 << ": " << ranked_ids[rank] << '\n';
        }
        for (std::size_t rank = 0; rank < limit; ++rank) {
            const auto& candidate = reranked_candidates[rank];
            out_file << "After-Rank-" << rank + 1 << ": " << ranked_ids.at(static_cast<std::size_t>(candidate.initial_rank)) << '\n';
            out_file << "After-Inliers-" << rank + 1 << ": " << (candidate.is_valid ? candidate.ransac_inliers : 0) << '\n';
            out_file << "After-MedianError-" << rank + 1 << ": ";
            if (candidate.is_valid) {
                out_file << candidate.median_error;
            } else {
                out_file << "NA";
            }
            out_file << '\n';
        }
        for (std::size_t rank = 0; rank < std::min(matches_ranked_candidates.size(), std::size_t{10}); ++rank) {
            const auto& candidate = matches_ranked_candidates[rank];
            out_file << "Matches-Rank-" << rank + 1 << ": " << ranked_ids.at(static_cast<std::size_t>(candidate.initial_rank)) << '\n';
            out_file << "Matches-Count-" << rank + 1 << ": " << candidate.sift_matches << '\n';
        }

        image_search::print_retrieval_metrics(out_file, "Before", r5, r10, ap10);
        image_search::print_retrieval_metrics(out_file, "Matches", matches_r5, matches_r10, matches_ap10);
        image_search::print_retrieval_metrics(out_file, "After", after_r5, after_r10, after_ap10);
    }
    // compute mean metrics
    const double mean_matches_recall5 = total_matches_recall5 / query_count;
    const double mean_matches_recall10 = total_matches_recall10 / query_count;
    const double matches_map10 = total_matches_ap10 / query_count;
    double mean_recall5 = total_recall5 / query_count;
    double mean_recall10 = total_recall10 / query_count;
    double map10 = total_ap10 / query_count;
    const double mean_after_recall5 = total_after_recall5 / query_count;
    const double mean_after_recall10 = total_after_recall10 / query_count;
    const double after_map10 = total_after_ap10 / query_count;
    double avg_time = total_time_ms / query_count;
    const double avg_verification_time = total_verification_time_ms / query_count;
    const double avg_total_time = avg_time + avg_verification_time;

    image_search::write_retrieval_summary(out_file, "Before", mean_recall5, mean_recall10, map10);
    image_search::write_retrieval_summary(out_file, "Matches", mean_matches_recall5, mean_matches_recall10, matches_map10);
    image_search::write_retrieval_summary(out_file, "After", mean_after_recall5, mean_after_recall10, after_map10);
    out_file << "AverageCandidateTimeMs: " << avg_time << '\n';
    out_file << "AverageVerificationTimeMs: " << avg_verification_time << '\n';
    out_file << "AverageTotalTimeMs: " << avg_total_time << '\n';
    image_search::write_homography_summary(out_file, homography_metrics.relevant_pairs(),
        homography_metrics.valid_rate(), homography_metrics.accurate_rate_5px(),
        homography_metrics.mean_corner_error());
    image_search::write_group_summary(out_file, "Illumination", grouped_metrics.illumination);
    image_search::write_group_summary(out_file, "Viewpoint", grouped_metrics.viewpoint);
    out_file.close();

    std::cout << "\n========================================\n";
    std::cout << "Evaluation Complete!\n";
    std::cout << "Results saved to: " << o << "\n";
    image_search::write_retrieval_summary(std::cout, "Before", mean_recall5, mean_recall10, map10);
    image_search::write_retrieval_summary(std::cout, "Matches", mean_matches_recall5, mean_matches_recall10, matches_map10);
    image_search::write_retrieval_summary(std::cout, "After", mean_after_recall5, mean_after_recall10, after_map10);
    std::cout << "Average candidate time: " << avg_time << " ms\n";
    std::cout << "Average verification time: " << avg_verification_time << " ms\n";
    std::cout << "Average total time: " << avg_total_time << " ms\n";
    std::cout << "Average matching time: " << total_matching_time_ms / query_count << " ms\n";
    image_search::write_homography_summary(std::cout, homography_metrics.relevant_pairs(),
        homography_metrics.valid_rate(), homography_metrics.accurate_rate_5px(),
        homography_metrics.mean_corner_error());
    image_search::write_group_summary(std::cout, "Illumination", grouped_metrics.illumination);
    image_search::write_group_summary(std::cout, "Viewpoint", grouped_metrics.viewpoint);
    std::cout << "SIFT cache hits: " << feature_store.cache_hits() << '\n';
    std::cout << "SIFT extractions: " << feature_store.extractions() << '\n';
    std::cout << "Queries with fewer than " << C << " candidates: " << queries_with_fewer_than_C << " / " << query_count << '\n';
    std::cout << "========================================\n";

    // debug print
    std::cout << "D: " << D << '\n';
    std::cout << "S: " << S << '\n';
    std::cout << "Vocab: " << vocab << '\n';
    std::cout << "C: " << C << '\n';
    std::cout << "rho: " << rho << '\n';
    std::cout << "tau: " << tau << '\n';
    std::cout << "T: " << T_max << '\n';
    std::cout << "p: " << p << '\n';
    std::cout << "adaptive: " << adaptive << '\n';
    std::cout << "Seed: " << seed << '\n';
    std::cout << "HP: " << hp << '\n';
    std::cout << "MIR: " << mir << '\n';
    std::cout << "Set: " << set <<  '\n';
    std::cout << "Output: " << o <<  '\n';
    std::cout << "Split: " << split <<  '\n';
    std::cout << "Method: " << method <<  '\n';
    std::cout << "k: " << k << '\n';
    std::cout << "L: " << L << '\n';
    std::cout << "w: " << w << '\n';
    std::cout << "kproj: " << kproj << '\n';
    std::cout << "M: " << M << '\n';
    std::cout << "probes: " << probes << '\n';
    std::cout << "kclusters: " << kclusters << '\n';
    std::cout << "nprobe: " << nprobe << '\n';
    std::cout << "nbits: " << nbits << '\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr << "Error: " << error.what() << '\n';
    return 1;
}
