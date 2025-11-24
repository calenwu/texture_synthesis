SRC_DIR     = src
INC_DIR     = include
BUILD_MODE ?= release
INT_DIR     = build/$(BUILD_MODE)
TARGET      = fts

CXX = g++

CXXFLAGS = -std=c++20 -march=native 
OPTFLAGS = -O3 -fno-lto -fno-tree-vectorize
DBGFLAGS = -g -O0 -DDEBUG
WARNFLAGS = -Wall -Werror
SIMDEFLAGS = -fopenmp-simd -DSIMDE_ENABLE_OPENMP

ifeq ($(BUILD_MODE),debug)
CXXFLAGS += $(DBGFLAGS)
# Uncomment to use sanitizers (not supported on Apple Silicon)
# CXXFLAGS += -fsanitize=address,leak,undefined -fno-omit-frame-pointer
# LDFLAGS += -fsanitize=address,leak,undefined
else ifeq ($(BUILD_MODE),test)
CXXFLAGS += $(OPTFLAGS)
else
CXXFLAGS += $(OPTFLAGS)
CXXFLAGS += -DNDEBUG # Disable assertions in release mode
endif

# Measurement options, uncomment as needed
CXXFLAGS += -DALIGN_ALLOC # Align memory allocations
CXXFLAGS += -DCALIBRATE   # Calibrate number of runs for measurements
CXXFLAGS += -DOVERHEAD    # Compute and correct by measurements overhead
CXXFLAGS += -DLOGGING     # Enable logging events during execution
CXXFLAGS += -DCOLD_CACHE  # Re-allocate memory between runs

# Include Likwid performance monitor
CXXFLAGS += -DLIKWID_PERFMON 
CXXFLAGS += -I/usr/local/include
LDFLAGS += -L/usr/local/lib -llikwid


## -MMD creates dependency list, but ignores system includes
## -MF specifies where to create the dependency file name
## -MP creates phony targets for headers (deals with deleted headers after
##  obj file has been compiled)
## -MT specifies the dependency target (path qualified obj file name)
CXXFLAGS += -I$(INC_DIR) -MT $@ -MMD -MP -MF $(@:.o=.d) $(WARNFLAGS) $(SIMDEFLAGS)

ALL_FILES := $(wildcard $(SRC_DIR)/**/**/**/*.cpp) $(wildcard $(SRC_DIR)/**/**/*.cpp) $(wildcard $(SRC_DIR)/**/*.cpp) $(wildcard $(SRC_DIR)/*.cpp)
ALL_HEADER_FILES := $(wildcard $(INC_DIR)/**/**/*.hpp) $(wildcard $(INC_DIR)/**/*.hpp) $(wildcard $(INC_DIR)/*.hpp)
CPP_FILES := $(ALL_FILES)

ALL_OBJ_FILES := $(CPP_FILES:$(SRC_DIR)/%.cpp=$(INT_DIR)/%.o)
DEP_FILES := $(CPP_FILES:$(SRC_DIR)/%.cpp=$(INT_DIR)/%.d)

SUB_DIRS := $(filter-out src, $(patsubst src/%,%, $(shell find src -type d)))
OBJ_DIRS := $(INT_DIR) $(addprefix $(INT_DIR)/, $(SUB_DIRS))

ifeq ($(USER),asgobbi)
  CPU := 12
else ifeq ($(USER),gtavernini)
  CPU := 13
else ifeq ($(USER),georye)
  CPU := 14
else ifeq ($(USER),jfreeman)
  CPU := 15
else
  $(error User $(USER) is not assigned to a CPU)
endif

.PHONY: compile run debug clean format plot test plot-only

compile: $(TARGET)

run: $(TARGET)
	@echo -e "RUN\t$(TARGET)"
	@sudo cset shield --exec -- taskset -c $(CPU) nice -n 5 likwid-perfctr -C 0 -g L2CACHE -o /dev/null -m ./$(TARGET)
## redirecting likwid output to /dev/null to avoid clutter

plot: run
	@echo "Generating performance plots..."
	@python3 scripts/plot_performance.py

debug:
	@$(MAKE) BUILD_MODE=debug

test:
	@$(MAKE) BUILD_MODE=test test-run

test-run: $(TARGET)
	@echo -e "RUN\t$(TARGET) --test"
	@sudo ./$(TARGET) --test

clean:
	@echo -e "RMRF\tbuild $(TARGET)"
	@rm -rf build $(TARGET) data/performance_data.csv plots/performance_plot.png

format:
	clang-format -i -style=Google $(ALL_FILES) $(ALL_HEADER_FILES)

$(ALL_OBJ_FILES): $(INT_DIR)/%.o: $(SRC_DIR)/%.cpp $(INT_DIR)/%.d | $(OBJ_DIRS)
	@echo -e "CC\t$<"
	@$(CXX) $(CXXFLAGS) -c -o $@ $<

$(TARGET): $(ALL_OBJ_FILES)
	@echo -e "LD\t$@"
	@$(CXX) $^ $(LDFLAGS) -o $@

$(DEP_FILES): $(INT_DIR)/%.d: ;

$(OBJ_DIRS):
	@echo -e "MKDIR\t$@"
	@mkdir -p $@

-include $(DEP_FILES)

plot-only:
	@echo "Generating performance plots from existing data..."
	@python3 scripts/plot_performance.py