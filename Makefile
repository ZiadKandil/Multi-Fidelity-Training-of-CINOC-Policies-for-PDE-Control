# Compiler
CXX = g++

# Compiler flags
CXXFLAGS = -std=c++17 -O2 -Wall

# Add the location of pybind
INCLUDES = $(shell python3 -m pybind11 --includes)

# Get the current version of python
VERSION = $(shell python3 -c "import sys; print('%d.%d' % sys.version_info[:2])")

# Add python libraries needed to run it in c++
LIBS = $(shell python$(VERSION)-config --ldflags --embed)

all: train evaluate

train: cpp/train

evaluate: cpp/evaluate

cpp/train: cpp/train.cpp
	$(CXX) $(CXXFLAGS) $(INCLUDES) cpp/train.cpp -o cpp/train $(LIBS)

cpp/evaluate: cpp/evaluate.cpp
	$(CXX) $(CXXFLAGS) $(INCLUDES) cpp/evaluate.cpp -o cpp/evaluate $(LIBS)

# Install the compiler and the Python files that C++ needs
setup:
	sudo apt install g++ python$(VERSION)-dev

clean:
	rm -f cpp/train cpp/evaluate

.PHONY: all train evaluate setup clean