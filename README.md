![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)  

---

# Image Processing Toolkit

A comprehensive Python-based image processing toolkit that provides various functionalities for color detection, image segmentation, histogram analysis, and shape feature extraction.

## Features

1. **Primary Color Detection (HSV)**  
   Detects primary colors in an image using HSV color space. Supported colors:  
   - Red, Green, Blue  
   - Yellow, Cyan, Magenta  
   - Black, White  

2. **Color-based Segmentation**  
   Segments an image based on color ranges and displays each color segment separately.

3. **Color Slicing**  
   Isolates a specific color range in an image using a cube-based approach in RGB space.

4. **Histogram Feature Analysis**  
   Calculates and displays various statistical features of image histograms:  
   - Mean, Standard Deviation, Skewness  
   - Energy, Entropy  

5. **Grayscale Segmentation and Labeling**  
   Segments a grayscale image using Otsu's thresholding and watershed algorithm, then labels the detected regions.

6. **Regional Histogram Analysis**  
   Computes histogram features for specific regions of interest in an image.

7. **Shape Feature Extraction**  
   Extracts various shape features from objects in an image:  
   - Area, Perimeter, Centroid  
   - Aspect Ratio, Extent, Solidity  
   - Equivalent Diameter  

## Installation

Clone this repository:

```bash
git clone <your-repo-url>
cd image-processing-toolkit
```

Install required dependencies:

```bash
pip install opencv-python numpy matplotlib scipy
```

## Usage

Run the main script and follow the prompts:

```bash
python image_processing.py
```

You'll be prompted to enter a number (1-7) to select which functionality to execute.

## Example

```python
# Load an image
image_path = 'your_image.jpg'

# Detect primary colors
colors = Detect_Primary_Colors_hsv(image_path)
print(f"Detected colors: {colors}")

# Segment by color
Segment_by_Color(image_path)

# And more...
```

## Functions Overview

- `Detect_Primary_Colors_hsv(image_path)`  
  Detects primary colors present in an image using HSV color ranges.

- `Segment_by_Color(image_path)`  
  Segments an image by color and displays each color segment.

- `Color_Slicing(image_path, target_color, cube_width)`  
  Isolates a specific color range using a cube-based approach.

- `Calculate_Histogram_Features(image_path)`  
  Calculates and displays histogram features of a grayscale image.

- `Segment_and_label_grayscale_image(image_path)`  
  Segments and labels objects in a grayscale image.

- `find_histogram_features_for_objects(image_path, regions)`  
  Calculates histogram features for specific regions in an image.

- `extract_shape_features(image_path)`  
  Extracts shape features from objects in a binary image.

## Dependencies

- OpenCV (`cv2`)
- NumPy (`numpy`)
- Matplotlib (`matplotlib`)
- SciPy (`scipy`)

## File Structure

```
image-processing-toolkit/
├── image_processing.py  # Main script with all functions
├── README.md           # This file
└── requirements.txt    # List of dependencies
```

## Contributing

Feel free to fork this repository and submit pull requests for any improvements.

## License

This project is open source and available under the MIT License.
