# Face and Eye Detection using Haar Cascade
## Name:sairam V
## Reg No:212225230237

## Aim

To detect faces in an individual image and a group image, and eyes in the individual image, using Haar Cascade classifiers with Python and OpenCV.

## Software Required

1. Anaconda - Python 3.7
2. OpenCV (cv2)
3. Matplotlib
4. Pre-trained Haar Cascade files that come with OpenCV (`haarcascade_frontalface_default.xml` and `haarcascade_eye_tree_eyeglasses.xml`)

## Algorithm:

### Step1:

Check that OpenCV is installed, that `CascadeClassifier` is available and where the Haar Cascade files are stored.

### Step2:

Read the individual image and the group image in grayscale.

### Step3:

Load the face cascade and the eye cascade classifiers and check that they loaded correctly.

### Step4:

Detect the faces in an image using `detectMultiScale()` and draw a rectangle around each face.

### Step5:

For eye detection, detect the faces first, take the upper 60 % of each face as the region of interest and detect the eyes in it with the eye cascade.

### Step6:

Apply face detection on both images and eye detection on the individual image.

### Step7:

Display the input images, the face detection results and the eye detection result.

## Program:

### Step 1: Check the OpenCV Installation

```python
import cv2

print("Version:", cv2.__version__)
print("CascadeClassifier:", hasattr(cv2, "CascadeClassifier"))
print("Haar Cascade Path:", cv2.data.haarcascades)
```

### Step 2 to 7: Face and Eye Detection

```python
import cv2
import matplotlib.pyplot as plt

# Step 1: Read images in grayscale
image1 = cv2.imread(
    r"face.jpeg",
    cv2.IMREAD_GRAYSCALE
)

image2 = cv2.imread(
    r"face1.jpg",
    cv2.IMREAD_GRAYSCALE
)

if image1 is None or image2 is None:
    raise FileNotFoundError("Check image paths")


# Step 2: Load Haar Cascade classifiers
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_eye_tree_eyeglasses.xml"
)

if face_cascade.empty() or eye_cascade.empty():
    raise RuntimeError("Cascade files not loaded")


# Step 3: Face detection
def detect_faces(gray_image):

    result = gray_image.copy()

    faces = face_cascade.detectMultiScale(
        gray_image,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )

    print("Faces detected:", len(faces))

    for (x, y, w, h) in faces:

        cv2.rectangle(
            result,
            (x, y),
            (x+w, y+h),
            255,
            2
        )

    return result


# Step 4: Improved eye detection
def detect_eyes(gray_image):

    result = gray_image.copy()

    faces = face_cascade.detectMultiScale(
        gray_image,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )

    for (x, y, w, h) in faces:

        # Extract upper 60% of face
        upper_face = gray_image[
            y:y + int(h * 0.60),
            x:x+w
        ]

        eye_roi = result[
            y:y + int(h * 0.60),
            x:x+w
        ]

        # Detect both eyes
        eyes = eye_cascade.detectMultiScale(
            upper_face,
            scaleFactor=1.05,
            minNeighbors=3,
            minSize=(10, 10)
        )

        print("Eyes detected:", len(eyes))

        # Draw rectangles
        for (ex, ey, ew, eh) in eyes:

            cv2.rectangle(
                eye_roi,
                (ex, ey),
                (ex+ew, ey+eh),
                255,
                2
            )

    return result


# Step 5: Detect faces in both images
face1 = detect_faces(image1)
face2 = detect_faces(image2)


# Step 6: Detect eyes only in individual image
eye1 = detect_eyes(image1)


# Step 7: Display output
plt.figure(figsize=(12, 16))

# INPUT IMAGES
plt.subplot(3, 2, 1)
plt.imshow(image1, cmap="gray")
plt.title("Input Image 1")
plt.axis("on")

plt.subplot(3, 2, 2)
plt.imshow(image2, cmap="gray")
plt.title("Input Group Image")
plt.axis("on")


# FACE DETECTION
plt.subplot(3, 2, 3)
plt.imshow(face1, cmap="gray")
plt.title("Face Detection - Individual")
plt.axis("on")

plt.subplot(3, 2, 4)
plt.imshow(face2, cmap="gray")
plt.title("Face Detection - Group")
plt.axis("on")


# EYE DETECTION
plt.subplot(3, 2, 5)
plt.imshow(eye1, cmap="gray")
plt.title("Eye Detection - Individual Only")
plt.axis("on")

plt.subplot(3, 2, 6)
plt.axis("off")

plt.tight_layout()
plt.show()
```

**Output:**
<img width="1187" height="1528" alt="image" src="https://github.com/user-attachments/assets/8784d56c-d9a4-4358-94a5-2c100a536776" />



## Result:

Thus, faces were successfully detected in the individual image (7 faces) and in the group image (9 detections) using the Haar Cascade classifier in Python and OpenCV. With the parameters used, the eye cascade did not detect any eyes in the individual image.
