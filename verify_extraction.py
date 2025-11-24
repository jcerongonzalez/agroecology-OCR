import cv2
import os
import sys
import numpy as np

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from preprocessing.extraction import extract_cells

def main():
    image_path = "data/processed/aligned_sample.jpg"
    output_path = "data/processed/extracted_cells_debug.jpg"
    
    if not os.path.exists(image_path):
        print(f"Error: Aligned image not found at {image_path}. Run verify_alignment.py first.")
        return

    print(f"Loading aligned image from {image_path}...")
    image = cv2.imread(image_path)
    
    try:
        print("Extracting cells...")
        cells = extract_cells(image, debug=True)
        print(f"Found {len(cells)} potential cells.")
        
        # Draw bounding boxes on a copy of the image
        debug_image = image.copy()
        for i, ((x, y, w, h), roi) in enumerate(cells):
            cv2.rectangle(debug_image, (x, y), (x + w, y + h), (0, 255, 0), 2)
            # Put index
            cv2.putText(debug_image, str(i), (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            
        print(f"Saving debug image to {output_path}...")
        cv2.imwrite(output_path, debug_image)
        
        # Save individual cells (optional, maybe just first few)
        cells_dir = "data/processed/cells"
        os.makedirs(cells_dir, exist_ok=True)
        for i, (_, roi) in enumerate(cells[:10]): # Save first 10 for check
            cv2.imwrite(os.path.join(cells_dir, f"cell_{i}.jpg"), roi)
            
        print("Done!")
        
    except Exception as e:
        print(f"Error during extraction: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
