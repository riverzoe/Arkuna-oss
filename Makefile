.PHONY: all build clean check_env test_muse_glimmer_kernels test_muse_glimmer_e2e test_json_grammar test_state_slot_pool serve

BUILD_DIR ?= build
PORT ?= 8096
JOBS ?= $(shell nproc)
MAKE_JOBS = $(if $(findstring jobserver,$(MAKEFLAGS)),,-j$(JOBS))
CMAKE_FLAGS ?=

all: build

build:
	@mkdir -p $(BUILD_DIR)
	@cd $(BUILD_DIR) && cmake $(CMAKE_FLAGS) .. && $(MAKE) $(MAKE_JOBS)

check_env: build
	@$(BUILD_DIR)/check_env

test_muse_glimmer_kernels: build
	@$(BUILD_DIR)/test_muse_glimmer_kernels

test_muse_glimmer_e2e: build
	@$(BUILD_DIR)/test_muse_glimmer_e2e

test_json_grammar: build
	@$(BUILD_DIR)/test_json_grammar

test_state_slot_pool: build
	@$(BUILD_DIR)/test_state_slot_pool

serve: build
	@python3 python/server.py --port $(PORT)

clean:
	@rm -rf $(BUILD_DIR)
