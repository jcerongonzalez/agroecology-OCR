import os
import sys
import cv2
import pandas as pd
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from preprocessing.alignment import detect_document
from preprocessing.extraction import extract_cells

def process_datasheet(image_path, output_csv_path, model=None):
    """
    Full pipeline to process a datasheet image.
    
    Args:
        image_path: Path to the input image.
        output_csv_path: Path to save the output CSV.
        model: Optional trained model for OCR (if None, uses placeholder).
        
    Returns:
        DataFrame with the extracted data.
    """
    
    print(f"Loading image from {image_path}...")
    image = cv2.imread(image_path)
    
    if image is None:
        raise ValueError(f"Could not load image from {image_path}")
    
    # Step 1: Align the document
    print("Aligning document...")
    try:
        aligned_image, _ = detect_document(image, debug=False)
    except Exception as e:
        print(f"Warning: Could not detect document edges. Using original image. Error: {e}")
        aligned_image = image
    
    # Step 2: Extract cells
    print("Extracting cells...")
    cells = extract_cells(aligned_image)
    print(f"Found {len(cells)} cells.")
    
    # Step 3: OCR each cell
    # For now, we'll use a placeholder since the model isn't trained yet
    results = []
    
    for i, ((x, y, w, h), cell_img) in enumerate(cells):
        if model is None:
            # Placeholder: use simple preprocessing to detect if cell is empty
            gray = cv2.cvtColor(cell_img, cv2.COLOR_BGR2GRAY)
            non_white_pixels = np.sum(gray < 240)
            
            if non_white_pixels > 50:
                predicted_text = f"[cell_{i}]"  # Placeholder
            else:
                predicted_text = ""
        else:
            # Use the trained model
            predicted_text = predict_with_model(model, cell_img)
        
        results.append({
            'cell_index': i,
            'x': x,
            'y': y,
            'width': w,
            'height': h,
            'text': predicted_text
        })
    
    # Step 4: Create DataFrame
    df = pd.DataFrame(results)
    
    # Save to CSV
    df.to_csv(output_csv_path, index=False)
    print(f"Saved results to {output_csv_path}")
    
    return df

def predict_with_model(model, cell_img):
    """
    Predict text from a cell image using the trained model.
    (To be implemented when model is trained)
    """
    # Preprocess the cell image
    # Run inference
    # Decode CTC output
    return "[TODO]"

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Process a datasheet image.')
    parser.add_argument('image', type=str, help='Path to the input image')
    parser.add_argument('--output', type=str, default='output.csv', help='Path to save the output CSV')
    parser.add_argument('--model', type=str, default=None, help='Path to trained model (optional)')
    
    args = parser.parse_args()
    
    process_datasheet(args.image, args.output, args.model)
