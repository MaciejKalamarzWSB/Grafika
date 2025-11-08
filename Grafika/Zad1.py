import cv2
import numpy as np
import matplotlib.pyplot as plt

filename = input("Podaj nazwę pliku z folderu 'images': ")

image_path = f"images/{filename}"

img = cv2.imread(image_path, cv2.IMREAD_COLOR)
if img is None:
    raise ValueError(f"Nie znaleziono pliku: {image_path}")

img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
plt.imshow(img_rgb)
plt.title("Original Image")
plt.axis(False)
plt.show()

original_height, original_width = img.shape[:2]
new_width = 256
scale = new_width / float(original_width)
new_height = int(original_height * scale)
img_resized = cv2.resize(img, (new_width, new_height))

img_resized_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
plt.imshow(img_resized_rgb)
plt.title(f"Resized Image ({new_width}px width)")
plt.axis('off')
plt.show()

print("Resized image shape:", img_resized.shape)
print(img_resized)

img_gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
plt.imshow(img_gray, cmap='gray')
plt.title("Grayscale Image")
plt.axis('off')
plt.show()

edges = cv2.Canny(img_gray, 100, 200)
plt.imshow(edges, cmap='gray')
plt.title("Edge Detection (Canny)")
plt.axis('off')
plt.show()