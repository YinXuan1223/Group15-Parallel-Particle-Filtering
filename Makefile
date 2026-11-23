CXX      ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -fopenmp
# Optional: make EXTRA="-march=native"
CXXFLAGS += $(EXTRA)
INC      := -Iinclude
BUILD    := build
LIB_SRC  := src/simulator.cpp src/resample.cpp src/filter.cpp
HEADERS  := $(wildcard include/pf/*.hpp)
APPS     := pf_main bench_resample test_correctness

all: $(addprefix $(BUILD)/,$(APPS))

$(BUILD)/%: apps/%.cpp $(LIB_SRC) $(HEADERS) | $(BUILD)
	$(CXX) $(CXXFLAGS) $(INC) $< $(LIB_SRC) -o $@

$(BUILD):
	mkdir -p $(BUILD)

test: $(BUILD)/test_correctness
	OMP_NUM_THREADS=$${OMP_NUM_THREADS:-4} ./$(BUILD)/test_correctness

clean:
	rm -rf $(BUILD)

.PHONY: all test clean
