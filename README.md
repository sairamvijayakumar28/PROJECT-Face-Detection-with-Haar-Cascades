# Image Segmentation and Object Detection using OpenCV

## Aim

To implement region of interest (ROI) segmentation, handwriting detection using Canny edge detection and contours, and colour based object (car) detection on images using Python and OpenCV.

## Software Required

1. Anaconda - Python 3.7
2. OpenCV (cv2)
3. NumPy
4. Matplotlib

## Algorithm:

### Step1:

Read the input image using OpenCV and convert it from BGR to RGB format for displaying.

### Step2:

Display the original image and define the region of interest (ROI) coordinates.

### Step3:

Create a blank mask, place the ROI on the mask and apply a bitwise AND operation to obtain the segmented ROI.

### Step4:

Read the handwritten image, convert it to grayscale and apply Gaussian blur to reduce noise.

### Step5:

Detect the edges using the Canny edge detector.

### Step6:

Find the contours in the edge image, filter them based on area and draw bounding boxes around them.

### Step7:

Read the car image, convert it to HSV colour space and create a colour mask using inRange.

### Step8:

Find the largest contour in the mask, draw a bounding box with the label and display the result.

## Program:

### Step 1 and 2: Read and Display the Original Image

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Read the image and convert the image into RGB
image = cv2.imread(r"moto.jpeg")
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Step 2: Display the original image
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis("on")
plt.show()
```

**Output:**

<img width="516" height="343" alt="image" src="https://github.com/user-attachments/assets/0e484d52-0e19-46cf-b2d2-ef473c81cef0" />


### Step 3: Segment the ROI using Bitwise AND

```python
roi = image[100:420, 200:550]  # ROI coordinates (adjust as needed)

# Create a blank mask of the same size as the original image
mask = np.zeros_like(image)

# Place the ROI on the mask
mask[100:420, 200:550] = roi
# Step 5: Perform bitwise conjunction of the two arrays using bitwise_and
segmented_roi = cv2.bitwise_and(image, mask)

# Step 6: Display the segmented ROI from the image
segmented_roi_rgb = cv2.cvtColor(segmented_roi, cv2.COLOR_BGR2RGB)
plt.imshow(segmented_roi_rgb)
plt.title("Segmented ROI")
plt.axis('off')
plt.show()
```

**Output:**

<img width="552" height="366" alt="image" src="https://github.com/user-attachments/assets/6ce460a2-082a-4561-ae8f-9cffac00b68e" />


### Step 4: Read the Handwritten Image

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Read the image and convert to RGB for displaying
image = cv2.imread(r"handwritten.jpeg")
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Original Image
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis("off")
plt.show()
```

**Output:**

<img width="227" height="410" alt="image" src="https://github.com/user-attachments/assets/10740b0b-f94b-4f0c-a7dd-65317c41ff5c" />


### Step 5: Grayscale, Gaussian Blur and Canny Edge Detection

```python
# Step 2: Convert the image to grayscale
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)  # Convert to grayscale

# Step 3: Apply Gaussian blur to reduce noise
blurred_image = cv2.GaussianBlur(gray_image, (5, 5), 0)  # Apply Gaussian blur (5x5 kernel)

# Step 5: Use Canny edge detector to find edges
edges = cv2.Canny(blurred_image, 50, 150)  # Detect edges using Canny (thresholds 50 and 150)

# Canny Edge Detection
plt.imshow(edges, cmap='gray')
plt.title("Canny Edge Detection")
plt.axis('off')
```

**Output:**
<img width="227" height="410" alt="image" src="https://github.com/user-attachments/assets/3a5ce5b3-7c7b-4d18-9654-643369bb8c18" />




### Step 6: Find Contours and Draw Bounding Boxes (Handwriting Detection)

```python
# Step 6: Find contours in the edged image
contours, _ = cv2.findContours(
    edges,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

# Step 7: Filter contours based on area and draw bounding boxes
result_image = image.copy()

for contour in contours:
    if cv2.contourArea(contour) > 50:

        x, y, w, h = cv2.boundingRect(contour)

        cv2.rectangle(
            result_image,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

# Step 8: Display Handwriting Detection Result
plt.figure(figsize=(12, 8))

plt.imshow(cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB))
plt.title("Handwriting Detection")
plt.axis('off')
plt.show()
```

**Output:**

<img width="365" height="657" alt="image" src="https://github.com/user-attachments/assets/5c3846b1-f2ba-4e5b-a2f9-7400e86ceec8" />


### Step 7 and 8: Colour Based Car Detection

```python
import cv2
import matplotlib.pyplot as plt

image_path = r"car.jpeg"

image = cv2.imread(image_path)

hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

lower = (30, 40, 30)
upper = (90, 255, 255)

mask = cv2.inRange(hsv, lower, upper)

contours, _ = cv2.findContours(
    mask,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

largest = max(contours, key=cv2.contourArea)

x, y, w, h = cv2.boundingRect(largest)

cv2.rectangle(
    image,
    (x, y),
    (x + w, y + h),
    (0, 255, 0),
    3
)

cv2.putText(
    image,
    "car",
    (x, y - 10),
    cv2.FONT_HERSHEY_SIMPLEX,
    1,
    (0, 255, 0),
    3
)

image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(10, 7))
plt.imshow(image)
plt.axis("off")
plt.show()
```
## Output:
<img width="449" height="559" alt="image" src="https://github.com/user-attachments/assets/ff966bbb-5e8f-4132-98f0-8e965797cf4e" />



## Result:

Thus, region of interest (ROI) segmentation, handwriting detection using Canny edge detection and contours, and colour based car detection were successfully implemented using Python and OpenCV.
