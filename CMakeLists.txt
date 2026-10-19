cmake_minimum_required(VERSION 3.20)
project(image_search LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)
find_package(Eigen3 REQUIRED)
add_executable(image_search
    src/main.cpp
    src/dataset.cpp
    src/sift_extract.cpp
    src/descriptor_pool.cpp
    src/kmeans.cpp 
    src/distance.cpp 
    src/representation.cpp
    #Here i will add more cpp files after creating them 
)


target_include_directories(image_search PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(image_search PRIVATE
    ${OpenCV_LIBS} #not needed 
)

# Link OpenCV
target_link_libraries(image_search PRIVATE ${OpenCV_LIBS}
Eigen3::Eigen
)


# Enable warnings 
target_compile_options(image_search PRIVATE -Wall -Wextra -Wpedantic)

add_executable(test_sift
    tests/test_sift.cpp
    src/sift_extract.cpp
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
)

add_executable(test_representation
    tests/test_representation.cpp
    src/representation.cpp
    src/sift_extract.cpp
    src/distance.cpp    # <-- Το χρειάζεται το vectorizer
)

target_include_directories(test_representation PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(test_representation PRIVATE
    ${OpenCV_LIBS}
)