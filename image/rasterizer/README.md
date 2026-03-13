# Basic Matmul Operator

## Overview

This operator implements basic matrix multiplication:
```
C = A @ B
```

Where:
- A: Input matrix of shape (M, K)
- B: Input matrix of shape (K, N)
- C: Output matrix of shape (M, N)

## Project Structure

```
experiment/catlass/basic_matmul_autogen/
├── CMakeLists.txt              # CMake build configuration
├── README.md                   # This file
└── basic_matmul.asc            # Main operator implementation
```

## Build Instructions

### Prerequisites

- CANN (Compute Architecture for Neural Networks) toolkit
- CMake 3.18 or higher
- C++17 compatible compiler
- Ascend NPU hardware

### Build Steps

1. Set up the environment:
```bash
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
```

2. Create build directory:
```bash
mkdir build
cd build
```

3. Configure and build:
```bash
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j
```

## Usage

### Running the Operator

```bash
# Basic usage with default parameters (M=256, N=512, K=1024, Device ID=0)
./basic_matmul

# Custom matrix dimensions
./basic_matmul 512 1024 2048

# With device ID
./basic_matmul 512 1024 2048 1
```

### Command Line Arguments

- `arg1`: M dimension (number of rows in matrix A)
- `arg2`: N dimension (number of columns in matrix B)
- `arg3`: K dimension (number of columns in A / rows in B)
- `arg4`: Device ID (optional, default: 0)

## Implementation Details

### Tile Configuration

- L1 Tile Shape: (128, 128, 128) - (M, N, K)
- L0 Tile Shape: (128, 128, 64) - (M, N, K)

### Data Types

- Input A/B: FP32 (single precision)
- Compute: FP32 (single precision)
- Output C: FP32 (single precision)

### Block Scheduler

The operator uses block swizzling for load balancing:
- Swizzle offset: 3
- Direction: 0 if M > N, 1 otherwise

## Accuracy Comparison

The operator includes built-in accuracy comparison with reference implementation. After execution, it will output:
- `Compare success.` if results match within tolerance (1e-3)
- `Compare failed. Error count: X` if there are mismatches

## Performance Considerations

1. **Tile Size**: The current tile configuration is optimized for typical matrix sizes. For very large or small matrices, consider adjusting L1/L0 tile shapes.

2. **Memory Layout**: Row-major layout is used for all matrices. For better cache utilization, consider column-major layout depending on access patterns.

3. **Batch Processing**: This implementation processes a single matrix multiplication. For batch operations, consider extending to batched matmul.

## Troubleshooting

### Common Issues

1. **ACL Error**: Ensure CANN environment is properly sourced and device is available.

2. **Memory Allocation Error**: Reduce matrix dimensions or check available device memory.

3. **Accuracy Issues**: 
   - Check if input data range is appropriate for FP32 precision
   - Consider using higher precision if precision loss is significant

## References

- [Catlass Documentation](https://github.com/cann/catlass)
- [CANN Developer Guide](https://www.hiascend.com/document)

## License

Copyright (c) 2025 Huawei Technologies Co., Ltd.
