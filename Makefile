CXX = g++
CXXFLAGS = -std=c++2a -O2 -Wall -Wextra -Wpedantic

OPENCV_CFLAGS = $(shell pkg-config --cflags opencv4)
OPENCV_LIBS = $(shell pkg-config --libs opencv4)

INCLUDES = -Iinclude $(OPENCV_CFLAGS)

TARGET = search

SRC = src/main.cpp \
src/dataset.cpp \
src/distance.cpp \
src/ranking.cpp \
src/sift_extract.cpp \
src/sift_matching.cpp \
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

OBJ = $(SRC:.cpp=.o)

$(TARGET): $(OBJ)
	$(CXX) $(OBJ) -o $(TARGET) $(OPENCV_LIBS)

%.o: %.cpp
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@

.PHONY: clean

clean:
	rm -f $(OBJ) $(TARGET)
