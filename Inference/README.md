# Set Card Inference Viewer

A GUI application that integrates YOLO card detection with feature classifiers to identify and annotate Set game cards in images.

## Overview

This tool runs a complete 5-model inference pipeline:
1. **YOLO** - Detects individual cards in images
2. **Color Classifier** - Identifies card color (Red, Green, Blue)
3. **Shape Classifier** - Identifies card shape (Oval, Diamond, Squiggle)
4. **Fill Classifier** - Identifies fill pattern (Full, Empty, Dashed)
5. **Number Classifier** - Identifies number of elements (1, 2, 3)

The application displays annotated images with color-coded bounding boxes (matching the detected card color) and text labels showing all card attributes.

## Features

- **Interactive Viewer** - Navigate through images with keyboard arrows
- **Real-time Inference** - Automatically runs all 5 models on each image
- **Color-Coded Annotations** - Bounding boxes match detected card colors
- **Batch Processing** - Process all images in a folder at once
- **Save Functionality** - Export annotated images for later review

## Installation

### Prerequisites

```bash
pip install torch torchvision
pip install ultralytics
pip install pillow
```

### Model Files

The application expects the following model files to exist:

- YOLO model: `../checkpoints_20250416_195906/best.pt`
- Color classifier: `../Classifier_Color/classifier_output/card_classifier_mobilenet_v3_small.pth`
- Shape classifier: `../Classifier_Shape/classifier_output/card_classifier_mobilenet_v3_small.pth`
- Fill classifier: `../Classifier_Fill/classifier_output/card_classifier_mobilenet_v3_small.pth`
- Number classifier: `../Classifier_Number/classifier_output/card_classifier_mobilenet_v3_small.pth`

All paths are relative to the parent directory (`Ver2_Yolo/`).

## Usage

### Interactive Mode (GUI)

```bash
# Launch GUI
python run_inference.py

# Launch with pre-selected input folder
python run_inference.py --input ../InputImages

# Specify custom output folder
python run_inference.py --input ../InputImages --output ../results
```

### GUI Workflow

1. Click **"Select Input Folder"** to choose a folder containing card images
2. The first image loads automatically with inference results
3. Use **Left/Right arrow keys** to navigate between images
4. Press **'S'** to save the current annotated image
5. Click **"Run Batch Inference"** to process all images at once

### Keyboard Shortcuts

| Key | Action |
|-----|--------|
| Left Arrow | Navigate to previous image |
| Right Arrow | Navigate to next image |
| S | Save current annotated image |
| Q | Quit application |

## Output

Annotated images are saved to the `output/` subfolder by default. Each annotated image includes:

- **Bounding boxes** in the detected card's color:
  - Red cards → Red bounding box (255, 0, 0)
  - Green cards → Green bounding box (0, 255, 0)
  - Blue cards → Blue bounding box (0, 0, 255)
- **Text labels** showing:
  - Card number (1-indexed)
  - Shape (Oval/Diamond/Squiggle)
  - Fill (Full/Empty/Dashed)
  - Number of elements (1/2/3)
  - Detection confidence score

## Batch Processing

The batch processing feature allows you to process multiple images without manual navigation:

1. Select input folder
2. Click **"Run Batch Inference"**
3. A progress window shows processing status
4. All annotated images are saved to `output/` folder

This is useful for processing large datasets or generating annotated images for presentations.

## Architecture

### Components

- **`model_manager.py`** - Handles model loading and inference
  - Singleton pattern for efficient memory usage
  - Lazy loading (models load on first use)
  - Automatic GPU/CPU detection
  - Centralized preprocessing for all classifiers

- **`run_inference.py`** - Main GUI application
  - Tkinter-based interface
  - Interactive image navigation
  - Real-time inference display
  - Batch processing capability

### Inference Pipeline

For each image:
1. Load image with PIL
2. Run YOLO detection → bounding boxes
3. For each detected card:
   - Crop card region
   - Run 4 classifiers in parallel
   - Collect predictions
4. Draw annotations:
   - Colored bounding boxes
   - Multi-line text labels
5. Display and/or save result

## Troubleshooting

### Models Not Loading

If you see "Model Loading Error", verify that all model files exist at the expected paths. The application looks for models relative to its parent directory.

### No Cards Detected

- Check if the YOLO model is detecting cards (confidence threshold is 0.25)
- Ensure input images contain clear, well-lit Set cards
- Try adjusting lighting or image quality

### GPU Memory Issues

If running out of GPU memory:
- The application automatically falls back to CPU
- Close other GPU-intensive applications
- Process images in smaller batches

### Classifier Errors

If individual card classifications fail, the application will:
- Print a warning to console
- Skip that card
- Continue processing other cards

## Performance

- **First image**: Slower (models loading)
- **Subsequent images**: Fast (models cached in memory)
- **Batch processing**: Efficient (single model load for all images)

GPU acceleration recommended for faster inference, but CPU mode works fine for small batches.

## Class Mappings

### Color Classifier
- Class 0: Red (RGB: 255, 0, 0)
- Class 1: Green (RGB: 0, 255, 0)
- Class 2: Blue (RGB: 0, 0, 255)

### Shape Classifier
- Class 0: Oval
- Class 1: Diamond
- Class 2: Squiggle

### Fill Classifier
- Class 0: Full
- Class 1: Empty
- Class 2: Dashed

### Number Classifier
- Class 0: 1 element
- Class 1: 2 elements
- Class 2: 3 elements

## Future Enhancements

Possible improvements:
- Set validation (check if detected cards form valid Sets)
- Adjustable confidence thresholds
- Export results to CSV/JSON
- Command-line only mode for headless servers
- Real-time webcam inference

## License

Part of the SetSolver Ver2_Yolo project.
