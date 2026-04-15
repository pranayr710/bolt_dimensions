# Bolt Dimensions - Sub-Pixel Metrology Pipeline

A high-precision industrial inspection tool designed for measuring the dimensions of **M16 Banjo Bolts** with sub-pixel accuracy. The system utilizes 1D edge profiling, parabolic interpolation, and RANSAC-based geometric fitting to ensure robust measurements even in noisy conditions.

## Features
- **Sub-Pixel Estimation**: Uses parabolic interpolation on gradient profiles for 0.01px level precision.
- **Robust Fitting**: RANSAC line fitting to filter out outliers and noise on bolt shafts.
- **Dual-Axis Measurement**: Concurrent measurement of shaft length (Horizontal) and diameter (Vertical).
- **Industrial Validation**: Fixed calibration scales with strict tolerance checking (±0.20 mm).
- **JSON Support**: Native JSON output for machine-to-machine integration.

## Project Structure
- `MetrologyEngine.cpp/hpp`: Core inspection logic and tolerance enforcement.
- `main.cpp`: CLI wrapper providing both human-readable and JSON results.
- `MathUtils.h`: Gaussian smoothing, gradient calculation, and sub-pixel interpolation.
- `GeometryFit.h`: RANSAC-based line fitting for shaft detection.

## Dependencies
- **CMake** (3.16+)
- **OpenCV** (4.5+)
- **Eigen3**

## Build Instructions
```bash
mkdir build
cd build
cmake ..
make
```

## Usage
Run the caliper on a target image:
```bash
./caliper path/to/image.jpg
```

For JSON output:
```bash
./caliper --json path/to/image.jpg
```

## Calibration & Tolerance
The engine is currently calibrated for the standard optical path used in `testcase_1.jpeg`:
- **Shaft Length Reference**: 47.00 mm
- **Shaft Diameter Reference**: 15.92 mm
- **Tolerance**: ±0.20 mm
- **Fixed Scales**:
  - X (Length): 0.06684 mm/px
  - Y (Diameter): 0.05763 mm/px

Any part exceeding these limits will be flagged as a **METRIC REJECT**.

## Authors
- **pranayr710**