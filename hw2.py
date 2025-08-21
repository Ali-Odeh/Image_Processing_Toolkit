import cv2
import numpy as np
from matplotlib import pyplot as plt
from scipy.stats import skew
import math

#__________________________________________ { P1 }
def Detect_Primary_Colors_hsv(image_path):

    image = cv2.imread(image_path)
    if image is None:
        print(f"Error loading image {image_path}")
        return


    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)


    colors_hsv = {
        'Red': [(0, 70, 50), (10, 255, 255), (170, 70, 50), (180, 255, 255)],
        'Green': [(50, 70, 50), (70, 255, 255)],
        'Blue': [(110, 70, 50), (130, 255, 255)],
        'Yellow': [(25, 70, 50), (35, 255, 255)],
        'Cyan': [(85, 70, 50), (95, 255, 255)],
        'Magenta': [(140, 70, 50), (160, 255, 255)],
        'Black': [(0, 0, 0), (180, 255, 80)],
        'White': [(0, 0, 200), (180, 25, 255)]
    }

    detected_colors = []


    for color_name, hsv_ranges in colors_hsv.items():

        if color_name == 'Red':
            lower_np1 = np.array(hsv_ranges[0], dtype="uint8")
            upper_np1 = np.array(hsv_ranges[1], dtype="uint8")
            lower_np2 = np.array(hsv_ranges[2], dtype="uint8")
            upper_np2 = np.array(hsv_ranges[3], dtype="uint8")

            mask1 = cv2.inRange(hsv_image, lower_np1, upper_np1)
            mask2 = cv2.inRange(hsv_image, lower_np2, upper_np2)
            mask = cv2.bitwise_or(mask1, mask2)
        else:
            lower_np = np.array(hsv_ranges[0], dtype="uint8")
            upper_np = np.array(hsv_ranges[1], dtype="uint8")
            mask = cv2.inRange(hsv_image, lower_np, upper_np)

        output = cv2.bitwise_and(image, image, mask=mask)
        if np.any(output):
            detected_colors.append(color_name)

    return detected_colors

#__________________________________________ { P2 }

def Segment_by_Color(img_path):
    img = cv2.imread(img_path)
    if img is None:
        print(f"Error loading image {img_path}")
        return

    hsv_image = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    colors_hsv = {
        'Red': [(0, 70, 50), (10, 255, 255), (170, 70, 50), (180, 255, 255)],
        'Green': [(50, 70, 50), (70, 255, 255)],
        'Blue': [(110, 70, 50), (130, 255, 255)],
        'Yellow': [(25, 70, 50), (35, 255, 255)],
        'Cyan': [(85, 70, 50), (95, 255, 255)],
        'Magenta': [(140, 70, 50), (160, 255, 255)],
        'Black': [(0, 0, 0), (180, 255, 80)],
        'White': [(0, 0, 200), (180, 25, 255)]
    }

    for color_name, hsv_ranges in colors_hsv.items():
        if color_name == 'Red':
            lower_np1 = np.array(hsv_ranges[0], dtype="uint8")
            upper_np1 = np.array(hsv_ranges[1], dtype="uint8")
            lower_np2 = np.array(hsv_ranges[2], dtype="uint8")
            upper_np2 = np.array(hsv_ranges[3], dtype="uint8")

            mask1 = cv2.inRange(hsv_image, lower_np1, upper_np1)
            mask2 = cv2.inRange(hsv_image, lower_np2, upper_np2)
            mask = cv2.bitwise_or(mask1, mask2)
        else:
            lower_np = np.array(hsv_ranges[0], dtype="uint8")
            upper_np = np.array(hsv_ranges[1], dtype="uint8")
            mask = cv2.inRange(hsv_image, lower_np, upper_np)

        segmented_img = cv2.bitwise_and(img, img, mask=mask)

        segmented_img_rgb = cv2.cvtColor(segmented_img, cv2.COLOR_BGR2RGB)

        plt.figure(figsize=(6, 6))
        plt.imshow(segmented_img_rgb)
        plt.title(f"Segment for {color_name}")
        plt.show()

#__________________________________________ { P3 }

def Color_Slicing(image_path, target_color, cube_width):
    # Load the image
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error loading image {image_path}")
        return

    half_width = cube_width // 2
    lower_bound = np.maximum(0, np.array(target_color) - half_width)
    upper_bound = np.minimum(255, np.array(target_color) + half_width)

    mask = cv2.inRange(image, lower_bound, upper_bound)

    isolated_color = cv2.bitwise_and(image, image, mask=mask)

    cv2.imshow('Isolated Color', isolated_color)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    return isolated_color

target_color = (128, 128, 255)
cube_width = 20

#__________________________________________ { P4 }

def Image_Entropy(img_hist):

    hist_normalized = img_hist / np.sum(img_hist)
    entropy = -np.sum(hist_normalized * np.log2(hist_normalized + 1e-7))  # Adding a small value to avoid log(0)
    return entropy

def Calculate_Histogram_Features(image_path):

    gray_image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if gray_image is None:
        print(f"Error loading image {image_path}")
        return


    hist = cv2.calcHist([gray_image], [0], None, [256], [0, 256]).flatten()
    mean_val = np.mean(gray_image)
    std_dev = np.std(gray_image)
    skewness_val = skew(gray_image.flatten())
    energy = np.sum(hist ** 2)
    entropy_val = Image_Entropy(hist)


    print(f"Mean: {mean_val}")
    print(f"Standard Deviation: {std_dev}")
    print(f"Skewness: {skewness_val}")
    print(f"Energy: {energy}")
    print(f"Entropy: {entropy_val}")


    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.imshow(gray_image, cmap='gray')
    plt.title('Grayscale Image')
    plt.axis('off')


    plt.subplot(1, 2, 2)
    plt.plot(hist, color='black')
    plt.title('Grayscale Histogram')
    plt.xlabel('Bins')
    plt.ylabel('Number of Pixels')
    plt.xlim([0, 256])
    plt.grid()


    plt.tight_layout()
    plt.show()

#__________________________________________ { P5 }
def Segment_and_label_grayscale_image(image_path):

    gray_image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if gray_image is None:
        print(f"Error loading image {image_path}")
        return


    blurred = cv2.GaussianBlur(gray_image, (5, 5), 0)


    _, otsu_thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)


    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(otsu_thresh, cv2.MORPH_OPEN, kernel, iterations=2)
    sure_bg = cv2.dilate(opening, kernel, iterations=3)


    sure_fg = cv2.erode(opening, kernel, iterations=3)
    unknown = cv2.subtract(sure_bg, sure_fg)

    _, markers = cv2.connectedComponents(sure_fg)

    markers = markers + 1
    markers[unknown == 255] = 0
    markers = cv2.watershed(cv2.cvtColor(gray_image, cv2.COLOR_GRAY2BGR), markers)

    labeled_image = cv2.cvtColor(gray_image, cv2.COLOR_GRAY2BGR)

    for label in np.unique(markers):
        if label == -1:  # Border
            continue
        if label == 1:  # Background
            continue

        mask = np.zeros(gray_image.shape, dtype="uint8")
        mask[markers == label] = 255
        cnts, _ = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for c in cnts:
            x, y, w, h = cv2.boundingRect(c)
            cv2.rectangle(labeled_image, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(labeled_image, f"Label {label}", (x, y - 15), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 0, 255), 2)


    cv2.imshow('Labeled Grayscale Image', labeled_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    labeled_image_path = 'labeled_grayscale_image.png'     # ***
    cv2.imwrite(labeled_image_path, labeled_image)

    return labeled_image_path

#__________________________________________ { P6 }

def Calculate_Histogram_Features_For_Region(image, x, y, width, height):

    cropped_image = image[y:y+height, x:x+width]

    hist = cv2.calcHist([cropped_image], [0], None, [256], [0, 256]).flatten()

    mean_val = np.mean(cropped_image)
    std_dev = np.std(cropped_image)
    skewness_val = skew(cropped_image.flatten())
    energy = np.sum(hist ** 2)
    entropy = -np.sum(hist / np.sum(hist) * np.log2(hist / np.sum(hist) + 1e-7))

    return mean_val, std_dev, skewness_val, energy, entropy

def find_histogram_features_for_objects(image_path, regions):

    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        print(f"Error loading image {image_path}")
        return

    for i, (x, y, width, height) in enumerate(regions):
        features = Calculate_Histogram_Features_For_Region(image, x, y, width, height)
        print(f"Object {i+1} at ({x},{y},{width},{height}): Mean={features[0]}, Std Dev={features[1]}, Skewness={features[2]}, Energy={features[3]}, Entropy={features[4]}")

#__________________________________________ { P7 }
def extract_shape_features(image_path):

    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        print(f"Error loading image {image_path}")
        return

    _, binary_image = cv2.threshold(image, 128, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    object_features = []

    for contour in contours:
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)

        M = cv2.moments(contour)
        cx = int(M['m10']/M['m00']) if M['m00'] != 0 else 0
        cy = int(M['m01']/M['m00']) if M['m00'] != 0 else 0
        aspect_ratio = M['m00'] / area if area != 0 else 0
        rect = cv2.minAreaRect(contour)
        width, height = rect[1]
        extent = area / (width * height) if width * height != 0 else 0
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        solidity = area / hull_area if hull_area != 0 else 0
        equivalent_diameter = np.sqrt(4*area/np.pi) if area != 0 else 0

        object_features.append({
            'Contour': contour,
            'Area': area,
            'Perimeter': perimeter,
            'Centroid': (cx, cy),
            'Aspect Ratio': aspect_ratio,
            'Extent': extent,
            'Solidity': solidity,
            'Equivalent Diameter': equivalent_diameter
        })

    return object_features
#__________________________________________
image_path = 'img3.jpg'

for _ in range(7):
    print(" \n\n*Note: to show another image/result Click at Close screen 'X' ")
    Num = input("\n____________________\nEnter any Part: ")

    if Num == '1':
        colors_present = Detect_Primary_Colors_hsv(image_path)
        print(f"The following primary colors are detected in the image: {', '.join(colors_present)}")

    elif Num == '2':
        print(" \n\n*Note: to show another image/result Click at Close screen 'X' ")
        Segment_by_Color(image_path)

    elif Num == '3':
        isolated_color_image = Color_Slicing(image_path, target_color, cube_width)

    elif Num == '4':
        Calculate_Histogram_Features(image_path)

    elif Num == '5':
        labeled_image_path = Segment_and_label_grayscale_image(image_path)
        print(f"Labeled image saved at {labeled_image_path}")

    elif Num == '6':
        regions = [
            (100, 100, 50, 50),
            (200, 200, 75, 75),
        ]
        find_histogram_features_for_objects(image_path, regions)

    elif Num == '7':
        features = extract_shape_features(image_path)
        for i, obj_features in enumerate(features, start=1):
            print(f"Object {i}:")
            print(f"  Area: {obj_features['Area']}")
            print(f"  Perimeter: {obj_features['Perimeter']}")
            print(f"  Centroid: {obj_features['Centroid']}")
            print(f"  Aspect Ratio: {obj_features['Aspect Ratio']}")
            print(f"  Extent: {obj_features['Extent']}")
            print(f"  Solidity: {obj_features['Solidity']}")
            print(f"  Equivalent Diameter: {obj_features['Equivalent Diameter']}")
            print("-------------")
















