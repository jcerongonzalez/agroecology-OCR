import cv2
import numpy as np

def detect_grid_lines(image):
    """
    Detects horizontal and vertical lines in the image.
    """
    # Convert to grayscale and adaptive threshold
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 11, 4)
    
    # Detect horizontal lines
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
    horizontal_mask = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, horizontal_kernel, iterations=2)
    
    # Detect vertical lines
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))
    vertical_mask = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, vertical_kernel, iterations=2)
    
    # Combine masks
    grid_mask = cv2.addWeighted(horizontal_mask, 1.0, vertical_mask, 1.0, 0.0)
    
    return grid_mask, horizontal_mask, vertical_mask

def extract_cells(image, debug=False):
    """
    Extracts cells from the aligned image based on grid detection.
    Returns a list of cell images and their coordinates.
    """
    grid_mask, h_mask, v_mask = detect_grid_lines(image)
    
    # Find contours of the grid cells
    # We use the combined grid mask to find the boxes
    # Dilation helps connect gaps
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    dilated_grid = cv2.dilate(grid_mask, kernel, iterations=2)
    
    # Invert the grid so lines are black and cells are white
    # The background (outside the table) will also be white if it wasn't part of the grid lines
    inverted_grid = cv2.bitwise_not(dilated_grid)
    
    cnts = cv2.findContours(inverted_grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = cnts[0] if len(cnts) == 2 else cnts[1]
    
    # Sort contours top-to-bottom, then left-to-right
    bounding_boxes = [cv2.boundingRect(c) for c in cnts]
    
    # Filter small noise and huge background
    image_area = image.shape[0] * image.shape[1]
    min_area = 500 
    max_area = image_area * 0.5 # Ignore if it's the whole page
    
    cells = []
    
    for (x, y, w, h) in bounding_boxes:
        area = w * h
        if area > min_area and area < max_area:
            roi = image[y:y+h, x:x+w]
            cells.append(((x, y, w, h), roi))
            
    # Sort cells
    # Simple sorting by Y then X might fail if rows are slightly tilted.
    # Better approach: Cluster Y coordinates to define rows.
    
    def sort_key(item):
        (x, y, w, h), _ = item
        return (y // (h//2) * (h//2), x) # Bin Y by half-height to group rows
        
    cells.sort(key=sort_key)
    
    return cells
