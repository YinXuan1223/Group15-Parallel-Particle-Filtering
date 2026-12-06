# Builds only the presentation driver; the main experiment's Makefile is untouched.
#   cd presentation_exp && make            (on the cluster: run -c 12 -- make EXTRA="-march=native")
ROOT     := ..
CXX      ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -fopenmp
CXXFLAGS += $(EXTRA)
INC      := -I$(ROOT)/include
LIB_SRC  := $(ROOT)/src/simulator.cpp $(ROOT)/src/resample.cpp $(ROOT)/src/filter.cpp
HEADERS  := $(wildcard $(ROOT)/include/pf/*.hpp)

all: build/pf_present

build/pf_present: pf_present.cpp $(LIB_SRC) $(HEADERS)
	mkdir -p build
	$(CXX) $(CXXFLAGS) $(INC) $< $(LIB_SRC) -o $@

clean:
	rm -rf build

.PHONY: all clean
