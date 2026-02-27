import cv2
import numpy as np
import matplotlib.pyplot as plt

def detect_radiation(image_path):
    # Load the X-ray image
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        print("Error: Image not found!")
        return
    
    # Apply Gaussian Blur to reduce noise
    blurred = cv2.GaussianBlur(image, (5, 5), 0)
    
    # Use adaptive thresholding to detect high-intensity regions
    thresholded = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    
    # Find contours of bright regions
    contours, _ = cv2.findContours(thresholded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Convert grayscale image to color for visualization
    image_color = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    
    # Draw detected regions on the image
    radiation_count = 0
    for contour in contours:
        area = cv2.contourArea(contour)
        if area > 100:  # Filter small areas
            cv2.drawContours(image_color, [contour], -1, (0, 0, 255), 2)  # Red color
            radiation_count += 1
    
    # Display the original and processed images
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.title("Original X-ray Image")
    plt.imshow(image, cmap='gray')
    
    plt.subplot(1, 2, 2)
    plt.title(f"Detected Radiation Regions (Count: {radiation_count})")
    plt.imshow(cv2.cvtColor(image_color, cv2.COLOR_BGR2RGB))
    plt.show()
    
    # Print radiation count
    print(f"Total radiation regions detected: {radiation_count}")

# Example usage
image_path = "/home/pratik/Object-Detection/image2.jpg"  # Replace with actual image path
detect_radiation(image_path)
