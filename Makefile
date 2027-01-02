CXX = g++
# Disable Eigen's internal threading, keeping our explicit OpenMP loops enabled.
CXXFLAGS = -std=c++2a -O2 -Wall -Wextra -Wpedantic -DEIGEN_DONT_PARALLELIZE

OPENCV_CFLAGS = $(shell pkg-config --cflags opencv4)
OPENCV_LIBS = $(shell pkg-config --libs opencv4)
EIGEN_CFLAGS = $(shell pkg-config --cflags eigen3)
OPENMP_FLAGS = -fopenmp

INCLUDES = -Iinclude $(OPENCV_CFLAGS) $(EIGEN_CFLAGS)

TARGET = verify
PAIR_TARGET = verify_pair
MATCH_TARGET = match_cache

SRC = src/main.cpp \
src/dataset.cpp \
src/distance.cpp \
src/ranking.cpp \
src/sift_extract.cpp \
src/sift_feature_cache.cpp \
src/sift_feature_store.cpp \
src/sift_matching.cpp \
src/homography.cpp \
src/ransac.cpp \
src/evaluation.cpp \
src/descriptor_pool.cpp \
src/output.cpp \
src/kmeans.cpp \
src/exact_search.cpp \
src/representation.cpp \
src/lsh.cpp \
src/hypercube.cpp \
src/ivfflat.cpp \
src/ivfpq.cpp \
src/reranking.cpp \
src/homography_evaluation.cpp \
src/grouped_evaluation.cpp \
src/index_cache.cpp \
src/image_manifest.cpp \
src/local_feature_writer.cpp \
src/local_feature_reader.cpp \
src/bovw_vocabulary.cpp \
src/bovw_encoding.cpp \
src/prepare.cpp \
src/retrieval.cpp


OBJ = $(SRC:.cpp=.o)

$(TARGET): $(OBJ)
	$(CXX) $(CXXFLAGS) $(OPENMP_FLAGS) $(OBJ) -o $(TARGET) $(OPENCV_LIBS)

PAIR_SRC = src/fixed_pair.cpp src/dataset.cpp src/sift_extract.cpp \
src/sift_matching.cpp src/homography.cpp src/ransac.cpp \
src/homography_evaluation.cpp src/image_manifest.cpp \
src/local_feature_reader.cpp src/local_feature_writer.cpp

$(PAIR_TARGET): $(PAIR_SRC)
	$(CXX) $(CXXFLAGS) $(OPENMP_FLAGS) $(INCLUDES) \
	-DIMAGE_SEARCH_SOURCE_DIR=\"$(CURDIR)\" $(PAIR_SRC) -o $(PAIR_TARGET) $(OPENCV_LIBS)

MATCH_SRC = src/cache_match.cpp src/evaluation.cpp src/dataset.cpp src/sift_matching.cpp \
src/homography.cpp src/ransac.cpp src/reranking.cpp src/homography_evaluation.cpp \
src/matcher_evaluation.cpp src/image_manifest.cpp \
src/local_feature_reader.cpp

$(MATCH_TARGET): $(MATCH_SRC)
	$(CXX) $(CXXFLAGS) $(OPENMP_FLAGS) $(INCLUDES) \
	-DIMAGE_SEARCH_SOURCE_DIR=\"$(CURDIR)\" $(MATCH_SRC) -o $(MATCH_TARGET) $(OPENCV_LIBS)


src/prepare.o: CXXFLAGS += -DIMAGE_SEARCH_SOURCE_DIR='"$(CURDIR)"'

%.o: %.cpp Makefile
	$(CXX) $(CXXFLAGS) $(OPENMP_FLAGS) $(INCLUDES) -c $< -o $@

.PHONY: clean

clean:
	rm -f $(OBJ) $(TARGET) $(PAIR_TARGET) $(MATCH_TARGET)
