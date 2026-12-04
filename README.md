# Industrial Bolt Metrology System

> **Moved.** This project is now part of [ForgeVision](https://github.com/pranayr710/forgevision) (`metrology/`), with its history kept. This repository is archived and no longer updated.


A vision system for bolt inspection and thread metrology. This system provides sub-pixel accuracy for measuring bolt diameters, lengths, and specialized thread parameters using advanced geometry extraction.

## 🚀 Features

- **Thread Metrology**: Algorithms for extracting thread crest geometry (major diameter, thread length).
- **Geometric Crest Selection**: Locks onto the physical crest peaks of the thread structure for unbiased diameter measurements.
- **Sub-Pixel Edges**: Parabolic interpolation and an ERF edge fit on gradient profiles. Measured on synthetic 8-bit edges: 0.003 px RMS (ERF) noise-free, 0.03 px with 2 grey levels of noise. On 10 real frames of one bolt, length repeats to 0.004 mm std (see ForgeVision `docs/metrology.md`). Absolute accuracy has not been checked against a gauge block.
- **Unified Analysis**: Single-ROI thread analysis for length extraction based on common-Y crest overlap.
- **Robust Calipers**: Multi-caliper edge extraction with continuity constraints and outlier rejection.
- **Web-Based UI**: Interactive interface for setting anchors, teaching tools, and visualizing inspection results in real-time.
- **API-First Design**: FastAPI-based backend for easy integration into manufacturing execution systems (MES).

## 🛠️ Methodology

### Thread Diameter Calculation
The system uses a geometric selection rule:
1. **Gradient Profile**: Scans each row for all gradient peaks (Sobel maxima).
2. **Strongest Edge Tracking**: Selects the strongest gradient peak as the thread boundary.
3. **Crest Extraction**: Identifies local extrema (one per tooth) from the smoothed edge profile.
4. **Constrained Fitting**: Fits an `x = constant` line through the median of detected crest tips, so the line follows the outer envelope of the thread.

### Thread Length Calculation
1. **Crest Mapping**: Extracts all crest points from both left and right thread boundaries within a single ROI.
2. **Common-Y Range**: Intersects the Y-ranges of left and right crests to define the valid thread region.
3. **Exact Boundary**: Measures length from the first matched crest to the last, so an incomplete tooth on one side is not counted.

## 📦 Installation

### Prerequisites
- Python 3.8+
- OpenCV
- FastAPI

### Setup
1. Clone the repository:
   ```bash
   git clone https://github.com/pranayr710/bolt_dimensions.git
   cd bolt_dimensions
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   # Windows:
   .\venv\Scripts\activate
   # Linux/Mac:
   source venv/bin/activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## 🚀 Usage

1. Start the server:
   ```bash
   python app.py
   ```

2. Open your browser and navigate to `http://localhost:8000`.

3. **Workflow**:
   - **Set Anchor**: Draw a box around a stable feature (e.g., the bolt head) to define the reference coordinate system.
   - **Add Tools**: Use "Diameter", "Length", or "Thread Analysis" tools to define measurement areas.
   - **Evaluate**: Run the inspection on the current image to see real-time results and visualizations.

## ⚙️ Configuration
The system stores "Recipes" in `recipe.json`, which contain:
- Anchor ROI and master pose.
- Measurement tool definitions (ROIs, nominals, tolerances).
- Calibration scales (`w_scale`, `l_scale`).

## 👥 Authors
- **pranayr710**: C++ sub-pixel engine, inspection server, specs.
- **Pradhumna Rahatkar**: pixel-to-mm conversion, section lengths, the bolt UI app, segmentation, pattern matching.
