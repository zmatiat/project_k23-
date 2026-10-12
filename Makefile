CXX = g++
CXXFLAGS = -std=c++2a -O2 -Wall -Wextra -Wpedantic
INCLUDES = -Iinclude

TARGET = search

SRC = src/main.cpp src/dataset.cpp src/distance.cpp src/ranking.cpp
OBJ = $(SRC:.cpp=.o)

$(TARGET): $(OBJ)
	$(CXX) $(OBJ) -o $(TARGET)

%.o: %.cpp
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@

.PHONY: clean

clean:
	rm -f $(OBJ) $(TARGET)
