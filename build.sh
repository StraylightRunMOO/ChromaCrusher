#!/bin/bash
# Build script for ChromaCrusher

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}=== ChromaCrusher Build Script ===${NC}"

# Default options
BUILD_TYPE="Release"
BUILD_EXAMPLES="ON"
BUILD_TESTS="ON"
BUILD_BENCHMARKS="ON"
USE_OKLAB="OFF"
ENABLE_ALPHA="OFF"
ENABLE_OPENMP="ON"

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --debug)
            BUILD_TYPE="Debug"
            shift
            ;;
        --no-examples)
            BUILD_EXAMPLES="OFF"
            shift
            ;;
        --no-tests)
            BUILD_TESTS="OFF"
            shift
            ;;
        --no-benchmarks)
            BUILD_BENCHMARKS="OFF"
            shift
            ;;
        --oklab)
            USE_OKLAB="ON"
            shift
            ;;
        --alpha)
            ENABLE_ALPHA="ON"
            shift
            ;;
        --no-openmp)
            ENABLE_OPENMP="OFF"
            shift
            ;;
        --help)
            echo "Usage: $0 [options]"
            echo ""
            echo "Options:"
            echo "  --debug           Build in debug mode"
            echo "  --no-examples     Don't build examples"
            echo "  --no-tests        Don't build tests"
            echo "  --no-benchmarks   Don't build benchmarks"
            echo "  --oklab           Enable Oklab color space"
            echo "  --alpha           Enable alpha channel support"
            echo "  --no-openmp       Disable OpenMP"
            echo "  --help            Show this help"
            exit 0
            ;;
        *)
            echo -e "${RED}Unknown option: $1${NC}"
            exit 1
            ;;
    esac
done

# Create build directory
mkdir -p build
cd build

echo ""
echo "Configuration:"
echo "  Build type: $BUILD_TYPE"
echo "  Examples: $BUILD_EXAMPLES"
echo "  Tests: $BUILD_TESTS"
echo "  Benchmarks: $BUILD_BENCHMARKS"
echo "  Oklab: $USE_OKLAB"
echo "  Alpha: $ENABLE_ALPHA"
echo "  OpenMP: $ENABLE_OPENMP"
echo ""

# Configure
echo -e "${YELLOW}Configuring...${NC}"
cmake .. \
    -DCMAKE_BUILD_TYPE=$BUILD_TYPE \
    -DCC_BUILD_EXAMPLES=$BUILD_EXAMPLES \
    -DCC_BUILD_TESTS=$BUILD_TESTS \
    -DCC_BUILD_BENCHMARKS=$BUILD_BENCHMARKS \
    -DCC_USE_OKLAB=$USE_OKLAB \
    -DCC_ENABLE_ALPHA=$ENABLE_ALPHA \
    -DCC_ENABLE_OPENMP=$ENABLE_OPENMP

# Build
echo ""
echo -e "${YELLOW}Building...${NC}"
make -j$(nproc)

echo ""
echo -e "${GREEN}Build complete!${NC}"
echo ""

# Run tests if built
if [ "$BUILD_TESTS" = "ON" ]; then
    echo -e "${YELLOW}Running tests...${NC}"
    ctest --output-on-failure || true
    echo ""
fi

# Print usage
echo "Executables:"
if [ "$BUILD_EXAMPLES" = "ON" ]; then
    echo "  ./build/bin/basic_quantize      - Basic usage example"
    echo "  ./build/bin/kmeans_comparison   - Compare palette algorithms"
    echo "  ./build/bin/temporal_coherence  - Video optimization demo"
    echo "  ./build/bin/cpp_example         - C++ API example"
fi
if [ "$BUILD_TESTS" = "ON" ]; then
    echo "  ./build/bin/test_quantize       - Test suite"
fi
if [ "$BUILD_BENCHMARKS" = "ON" ]; then
    echo "  ./build/bin/bench_quantize      - Performance benchmarks"
fi
