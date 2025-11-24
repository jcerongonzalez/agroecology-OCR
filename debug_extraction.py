import cv2
import os
import sys
import numpy as np

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from preprocessing.extraction import detect_grid_lines

def main():
    image_path = "data/processed/aligned_sample.jpg"
    
    if not os.path.exists(image_path):
        print(f"Error: Aligned image not found at {image_path}")
        return

    print(f"Loading aligned image from {image_path}...")
    image = cv2.imread(image_path)
    
    # 1. Check Thresholding
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 11, 4)
    cv2.imwrite("data/processed/debug_thresh.jpg", thresh)
    print("Saved debug_thresh.jpg")
    
    # 2. Check Line Detection
    grid_mask, h_mask, v_mask = detect_grid_lines(image)
    cv2.imwrite("data/processed/debug_grid_mask.jpg", grid_mask)
    cv2.imwrite("data/processed/debug_h_mask.jpg", h_mask)
    cv2.imwrite("data/processed/debug_v_mask.jpg", v_mask)
    print("Saved debug masks")
    
    # 3. Check Dilation
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    dilated_grid = cv2.dilate(grid_mask, kernel, iterations=2)
    cv2.imwrite("data/processed/debug_dilated.jpg", dilated_grid)
    print("Saved debug_dilated.jpg")

if __name__ == "__main__":
    main()
