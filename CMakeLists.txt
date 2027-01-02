cmake_minimum_required(VERSION 3.20)
project(image_search LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)
find_package(OpenMP REQUIRED)
find_package(Eigen3 REQUIRED)

add_compile_options(-O3 -march=native)

# Keep Eigen's small matching products serial; our OpenMP loops stay enabled.
add_compile_definitions(EIGEN_DONT_PARALLELIZE)

# Assignment 2 executable (the entry point remains src/main.cpp).
add_executable(verify
    src/main.cpp
    src/prepare.cpp
    src/retrieval.cpp
    src/dataset.cpp
    src/sift_extract.cpp
    src/sift_feature_cache.cpp
    src/sift_feature_store.cpp
    src/sift_matching.cpp
    src/ransac.cpp  
    src/homography.cpp
    src/descriptor_pool.cpp
    src/kmeans.cpp 
    src/representation.cpp
    src/distance.cpp
    src/ranking.cpp
    src/evaluation.cpp
    src/output.cpp
    src/exact_search.cpp
    src/lsh.cpp
    src/hypercube.cpp
    src/ivfflat.cpp
    src/ivfpq.cpp
    src/reranking.cpp
    src/homography_evaluation.cpp
    src/grouped_evaluation.cpp
    src/index_cache.cpp
    src/image_manifest.cpp
    src/local_feature_writer.cpp
    src/local_feature_reader.cpp
    src/bovw_vocabulary.cpp
    src/bovw_encoding.cpp
    
    #Here i will add more cpp files after creating them 
)

target_include_directories(verify PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_definitions(verify PRIVATE
    IMAGE_SEARCH_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
)

# Link OpenCV
target_link_libraries(verify PRIVATE
    ${OpenCV_LIBS}
    OpenMP::OpenMP_CXX
    Eigen3::Eigen
)

# Enable warnings 
target_compile_options(verify PRIVATE -Wall -Wextra -Wpedantic)

add_executable(verify_pair
    src/fixed_pair.cpp
    src/dataset.cpp
    src/sift_extract.cpp
    src/sift_matching.cpp
    src/homography.cpp
    src/ransac.cpp
    src/homography_evaluation.cpp
    src/image_manifest.cpp
    src/local_feature_reader.cpp
    src/local_feature_writer.cpp
)

target_include_directories(verify_pair PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_definitions(verify_pair PRIVATE
    IMAGE_SEARCH_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries(verify_pair PRIVATE
    ${OpenCV_LIBS}
    Eigen3::Eigen
)

target_compile_options(verify_pair PRIVATE -Wall -Wextra -Wpedantic)

add_executable(match_cache
    src/cache_match.cpp
    src/evaluation.cpp
    src/dataset.cpp
    src/sift_matching.cpp
    src/homography.cpp
    src/ransac.cpp
    src/reranking.cpp
    src/homography_evaluation.cpp
    src/matcher_evaluation.cpp
    src/image_manifest.cpp
    src/local_feature_reader.cpp
)

target_include_directories(match_cache PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_definitions(match_cache PRIVATE
    IMAGE_SEARCH_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries(match_cache PRIVATE
    ${OpenCV_LIBS}
    Eigen3::Eigen
)

target_compile_options(match_cache PRIVATE -Wall -Wextra -Wpedantic)

add_executable(test_sift
    tests/test_sift.cpp
    src/sift_extract.cpp
)

# RootSIFT extraction tests
add_executable(test_rootsift
    tests/test_rootsift.cpp
    src/sift_extract.cpp
)

target_include_directories(test_rootsift PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(test_rootsift PRIVATE
    ${OpenCV_LIBS}
)

target_include_directories(test_sift PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(test_sift PRIVATE
    ${OpenCV_LIBS}
)

add_executable(test_dataset
    tests/test_dataset.cpp
    src/dataset.cpp
)

target_include_directories(test_dataset PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

# Test descriptor pool (sampler)
add_executable(test_sampler
    tests/test_sampler.cpp
    src/dataset.cpp
    src/sift_extract.cpp
    src/descriptor_pool.cpp
)

target_include_directories(test_sampler PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(test_sampler PRIVATE
    ${OpenCV_LIBS}
)


add_executable(test_kmeans
    tests/test_kmeans.cpp
    src/dataset.cpp
    src/sift_extract.cpp
    src/descriptor_pool.cpp
    src/kmeans.cpp
)

target_include_directories(test_kmeans PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(test_kmeans PRIVATE
    ${OpenCV_LIBS}
    OpenMP::OpenMP_CXX
)



add_executable(test_representation
    tests/test_representation.cpp
    src/representation.cpp
    src/sift_extract.cpp
    src/distance.cpp    
)

target_include_directories(test_representation PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(test_representation PRIVATE
    ${OpenCV_LIBS}
)

add_executable(test_exact
    tests/test_exact.cpp
    src/exact_search.cpp
    src/ranking.cpp
    src/distance.cpp
)

target_include_directories(test_exact PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

add_executable(test_evaluation
    tests/test_evaluation.cpp
    src/evaluation.cpp
)

target_include_directories(test_evaluation PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

add_executable(test_output
    tests/test_output.cpp
    src/output.cpp
)

target_include_directories(test_output PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

add_executable(test_exact_integration
    tests/test_exact_integration.cpp
    src/dataset.cpp
    src/sift_extract.cpp
    src/kmeans.cpp
    src/representation.cpp
    src/distance.cpp
    src/ranking.cpp
    src/exact_search.cpp
)

target_include_directories(test_exact_integration PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(test_exact_integration PRIVATE
    ${OpenCV_LIBS}
    OpenMP::OpenMP_CXX
)

add_executable(test_lsh
    tests/test_lsh.cpp
    src/lsh.cpp
    src/ranking.cpp   
    src/distance.cpp  
)

target_include_directories(test_lsh PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

add_executable(test_hypercube
    tests/test_hypercube.cpp
    src/hypercube.cpp
    src/ranking.cpp    
    src/distance.cpp    
)
target_include_directories(test_hypercube PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)

add_executable(test_ivfflat
    tests/test_ivfflat.cpp
    src/ivfflat.cpp
    src/kmeans.cpp
    src/distance.cpp
)

target_include_directories(test_ivfflat PRIVATE include)

target_link_libraries(test_ivfflat PRIVATE
    ${OpenCV_LIBS}
    OpenMP::OpenMP_CXX
)

add_executable(test_ivfpq
    tests/test_ivfpq.cpp
    src/ivfpq.cpp
    src/ivfflat.cpp
    src/kmeans.cpp
    src/distance.cpp
)

target_include_directories(test_ivfpq PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(test_ivfpq PRIVATE
    ${OpenCV_LIBS}
    OpenMP::OpenMP_CXX
)

add_executable(test_sift_matching
    tests/test_sift_matching.cpp
    src/sift_matching.cpp
)

target_include_directories(test_sift_matching PRIVATE include)
target_link_libraries(test_sift_matching PRIVATE ${OpenCV_LIBS} Eigen3::Eigen)

add_executable(test_homography
    tests/test_homography.cpp
    src/homography.cpp
)
target_include_directories(test_homography PRIVATE include)
target_link_libraries(test_homography PRIVATE ${OpenCV_LIBS} Eigen3::Eigen)

add_executable(test_ransac
    tests/test_ransac.cpp
    src/ransac.cpp
    src/homography.cpp
)
target_include_directories(test_ransac PRIVATE include)
target_link_libraries(test_ransac PRIVATE 
    ${OpenCV_LIBS} 
    Eigen3::Eigen
)

add_executable(test_sift_feature_cache
    tests/test_sift_feature_cache.cpp
    src/sift_feature_cache.cpp
    src/sift_extract.cpp
)
target_include_directories(test_sift_feature_cache PRIVATE include)
target_link_libraries(test_sift_feature_cache PRIVATE ${OpenCV_LIBS})

add_executable(test_sift_feature_store
    tests/test_sift_feature_store.cpp
    src/sift_feature_store.cpp
    src/sift_feature_cache.cpp
    src/sift_extract.cpp
)
target_include_directories(test_sift_feature_store PRIVATE include)
target_link_libraries(test_sift_feature_store PRIVATE ${OpenCV_LIBS})
add_executable(test_reranking
    tests/test_reranking.cpp
    src/reranking.cpp
)
target_include_directories(test_reranking PRIVATE include)

add_executable(test_homography_evaluation
    tests/test_homography_evaluation.cpp
    src/homography_evaluation.cpp
)
target_include_directories(test_homography_evaluation PRIVATE include)
target_link_libraries(test_homography_evaluation PRIVATE ${OpenCV_LIBS} Eigen3::Eigen)

# Linux integration test: launches verify against temporary HPatches fixtures.
add_executable(test_homography_metrics_integration
    tests/test_homography_metrics_integration.cpp
)
add_dependencies(test_homography_metrics_integration verify)

add_executable(test_grouped_evaluation
    tests/test_grouped_evaluation.cpp
    src/grouped_evaluation.cpp
    src/homography_evaluation.cpp
)
target_include_directories(test_grouped_evaluation PRIVATE include)
target_link_libraries(test_grouped_evaluation PRIVATE ${OpenCV_LIBS} Eigen3::Eigen)

add_executable(test_index_cache
    tests/test_index_cache.cpp
    src/index_cache.cpp
    src/lsh.cpp
    src/hypercube.cpp
    src/ivfflat.cpp
    src/ivfpq.cpp
    src/kmeans.cpp
    src/ranking.cpp
    src/distance.cpp
)
target_include_directories(test_index_cache PRIVATE include)
target_link_libraries(test_index_cache PRIVATE ${OpenCV_LIBS} OpenMP::OpenMP_CXX)

add_executable(test_image_manifest
    tests/test_image_manifest.cpp
    src/image_manifest.cpp
)

target_include_directories(test_image_manifest PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

add_executable(test_local_feature_writer
    tests/test_local_feature_writer.cpp
    src/local_feature_writer.cpp
    src/image_manifest.cpp
)

target_include_directories(test_local_feature_writer PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(test_local_feature_writer PRIVATE
    ${OpenCV_LIBS}
)

add_executable(test_local_feature_reader
    tests/test_local_feature_reader.cpp
    src/local_feature_reader.cpp
    src/local_feature_writer.cpp
    src/image_manifest.cpp
)

target_include_directories(test_local_feature_reader PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(test_local_feature_reader PRIVATE
    ${OpenCV_LIBS}
)

add_executable(test_cache_match
    tests/test_cache_match.cpp
    src/local_feature_writer.cpp
    src/image_manifest.cpp
)

target_include_directories(test_cache_match PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(test_cache_match PRIVATE
    ${OpenCV_LIBS}
)

add_dependencies(test_cache_match match_cache)

add_executable(test_matcher_evaluation
    tests/test_matcher_evaluation.cpp
    src/matcher_evaluation.cpp
    src/homography_evaluation.cpp
)

target_include_directories(test_matcher_evaluation PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(test_matcher_evaluation PRIVATE
    ${OpenCV_LIBS}
    Eigen3::Eigen
)

target_compile_options(test_matcher_evaluation PRIVATE -Wall -Wextra -Wpedantic)

add_executable(test_bovw_vocabulary
    tests/test_bovw_vocabulary.cpp
    src/bovw_vocabulary.cpp
    src/dataset.cpp
    src/kmeans.cpp
    src/local_feature_reader.cpp
    src/local_feature_writer.cpp
    src/image_manifest.cpp
)

target_include_directories(test_bovw_vocabulary PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(test_bovw_vocabulary PRIVATE
    ${OpenCV_LIBS}
    OpenMP::OpenMP_CXX
)

add_executable(test_bovw_encoding
    tests/test_bovw_encoding.cpp
    src/bovw_encoding.cpp
    src/representation.cpp
    src/distance.cpp
    src/sift_extract.cpp
    src/local_feature_reader.cpp
    src/local_feature_writer.cpp
    src/image_manifest.cpp
)

target_include_directories(test_bovw_encoding PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(test_bovw_encoding PRIVATE
    ${OpenCV_LIBS}
    OpenMP::OpenMP_CXX
    Eigen3::Eigen
)
