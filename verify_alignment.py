import cv2
import os
import sys

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from preprocessing.alignment import detect_document

def main():
    image_path = "data/raw/sample_datasheet.jpg"
    output_path = "data/processed/aligned_sample.jpg"
    
    if not os.path.exists(image_path):
        print(f"Error: Image not found at {image_path}")
        return

    print(f"Loading image from {image_path}...")
    image = cv2.imread(image_path)
    
    try:
        print("Detecting document...")
        # Modified to return contour for debugging
        warped, contour = detect_document(image, debug=True)
        
        # Debug: Draw the contour on the original image
        debug_img = image.copy()
        cv2.drawContours(debug_img, [contour], -1, (0, 255, 0), 5)
        cv2.imwrite("data/processed/debug_alignment_contour.jpg", debug_img)
        print("Saved debug_alignment_contour.jpg")
        
        # Create processed directory if it doesn't exist
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        print(f"Saving aligned image to {output_path}...")
        cv2.imwrite(output_path, warped)
        print(f"Aligned image shape: {warped.shape}")
        print("Done!")
        
    except Exception as e:
        print(f"Error during alignment: {e}")

if __name__ == "__main__":
    main()
