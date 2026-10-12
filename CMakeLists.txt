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