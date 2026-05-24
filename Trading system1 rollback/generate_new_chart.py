import numpy as np
import cv2

# Create a black image
img = np.zeros((100, 100, 3), dtype=np.uint8)
# Save the image
cv2.imwrite("new_chart.png", img)

print("Dummy 'new_chart.png' created.")
