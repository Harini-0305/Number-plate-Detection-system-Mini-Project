import cv2
import imutils
import easyocr
import numpy as np

# Step 1: Load Image
image_path = "car.jpg"
image = cv2.imread(image_path)
if image is None:
    print("Error: Could not load image.")
    exit()

image = imutils.resize(image, width=600)

# Step 2: Preprocess
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
gray = cv2.bilateralFilter(gray, 11, 17, 17)
edged = cv2.Canny(gray, 30, 200)

# Step 3: Find Contours
cnts = cv2.findContours(edged.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
cnts = imutils.grab_contours(cnts)
cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:10]

plate_cnt = None
for c in cnts:
    peri = cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, 0.018 * peri, True)
    if len(approx) == 4:
        plate_cnt = approx
        break

if plate_cnt is None:
    print("No license plate detected.")
    exit()

# Step 4: Mask & Crop Plate
mask = np.zeros(gray.shape, np.uint8)
cv2.drawContours(mask, [plate_cnt], 0, 255, -1)
cv2.bitwise_and(image, image, mask=mask)

(x, y) = np.where(mask == 255)
(topx, topy) = (np.min(x), np.min(y))
(bottomx, bottomy) = (np.max(x), np.max(y))
cropped = gray[topx:bottomx+1, topy:bottomy+1]

# Step 5: OCR
reader = easyocr.Reader(['en'])
result = reader.readtext(cropped)

if result:
    text = result[0][1]  # Detected plate number
    print("Detected Plate Number:", text)

    # Draw bounding box & text on image
    cv2.drawContours(image, [plate_cnt], -1, (0, 255, 0), 3)
    cv2.putText(image, text, (topy, topx - 10), cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 255, 0), 2, cv2.LINE_AA)

    # Show both original and cropped
    cv2.imshow("Detected License Plate", image)
    cv2.imshow("Plate Region", cropped)
else:
    print("No text detected on plate.")
    exit()

cv2.waitKey(0)
cv2.destroyAllWindows()
