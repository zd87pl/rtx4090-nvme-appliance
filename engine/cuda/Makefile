BUILD_DIR ?= build
ENABLE_CUDA ?= AUTO
CUDA_ARCH ?= 89

.PHONY: all configure build test cuda clean

all: build test

configure:
	cmake -S . -B $(BUILD_DIR) -DEMOE_ENABLE_CUDA=$(ENABLE_CUDA) -DCMAKE_CUDA_ARCHITECTURES=$(CUDA_ARCH)

build: configure
	cmake --build $(BUILD_DIR)

test: build
	ctest --test-dir $(BUILD_DIR) --output-on-failure

cuda:
	cmake -S . -B $(BUILD_DIR) -DEMOE_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=$(CUDA_ARCH)
	cmake --build $(BUILD_DIR)
	ctest --test-dir $(BUILD_DIR) --output-on-failure

clean:
	rm -rf $(BUILD_DIR)
