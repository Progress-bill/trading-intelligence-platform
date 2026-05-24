import numpy as np
import cv2
import os

# Create dataset directory if it doesn't exist
if not os.path.exists("dataset"):
    os.makedirs("dataset")

# Create dummy images
for i in range(1, 4):
    # Create a black image
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    # Save the image
    cv2.imwrite(f"dataset/chart{i}.png", img)

print("Dummy images created.")
