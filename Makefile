CXX = g++
CXXFLAGS = -std=c++2a -O2 -Wall -Wextra -Wpedantic
INCLUDES = -Iinclude

TARGET = search


<<<<<<< HEAD
SRC = src/main.cpp src/dataset.cpp src/distance.cpp src/ranking.cpp  src/sift_extract.cpp src/evaluation.cpp src/descriptor_pool.cpp src/outputs.cpp src/kmeans.cpp src/exact_search.cpp  src/representation.cpp 
=======
SRC = src/main.cpp src/dataset.cpp src/distance.cpp src/ranking.cpp  src/sift_extract.cpp src/evaluation.cpp src/descriptor_pool.cpp src/outputs.cpp src/kmeans.cpp src/exact_search.cpp
>>>>>>> main
>>>>>>> main
OBJ = $(SRC:.cpp=.o)

$(TARGET): $(OBJ)
	$(CXX) $(OBJ) -o $(TARGET)

%.o: %.cpp
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@

.PHONY: clean

clean:
	rm -f $(OBJ) $(TARGET)
