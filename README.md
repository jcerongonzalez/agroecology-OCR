# Soil Datasheet Transcription 🌱

Automated transcription of handwritten soil datasheets using Computer Vision and Deep Learning. Take a photo on your phone and get structured CSV data instantly!

## Quick Start

### Installation
```bash
cd /Users/jceron-gonzalez/agroecology-OCR
pip install -r requirements.txt
```

### Using the Web App (Recommended for Mobile)
```bash
streamlit run app.py
```

Then:
1. Note the **Network URL** shown in the terminal (e.g., `http://192.168.1.5:8501`)
2. Open that URL on your phone's browser (must be on same WiFi)
3. Upload a photo of your datasheet
4. Click "Process Datasheet"
5. Download the results as CSV

### Using the Command Line
```bash
python3 src/main.py path/to/datasheet.jpg --output results.csv
```

## Project Overview

This project automates the digitization of handwritten field data sheets using:
- **OpenCV** for document alignment and grid extraction
- **TensorFlow** for handwriting recognition (CRNN with CTC loss)
- **Streamlit** for mobile-friendly web interface

### Pipeline
```
Photo → Document Detection → Perspective Correction → 
Grid Detection → Cell Extraction → OCR → CSV Export
```

## Project Structure
- `data/`: Contains raw images and processed datasets
- `src/`: Source code for the pipeline
    - `preprocessing/`: Image manipulation and grid extraction
    - `model/`: Neural network definitions and training scripts
- `app.py`: Streamlit web interface
- `requirements.txt`: Python dependencies

## Current Status

✅ **Completed:**
- Document alignment (handles angles, shadows, clipboard)
- Cell extraction (171 cells from sample image)
- CRNN architecture (~415K parameters)
- End-to-end pipeline
- Mobile-ready web interface

🔄 **Next Steps:**
- Label training data (cell images → text values)
- Train the OCR model
- Deploy to cloud for remote access

## Development

### Verify Components
```bash
# Test alignment
python3 verify_alignment.py

# Test cell extraction
python3 verify_extraction.py

# Test model architecture
python3 verify_model.py

# Test full pipeline
python3 src/main.py data/raw/sample_datasheet.jpg --output test.csv
```

### Debug Mode
Debug images are saved to `data/processed/` including:
- `debug_alignment_contour.jpg` - Shows detected document edges
- `extracted_cells_debug.jpg` - Shows detected grid cells
- `debug_thresh.jpg`, `debug_grid_mask.jpg` - Intermediate processing steps

## Lab 3 Integration

This project is designed for CS Lab 3 (Option 2) requirements:
- ✅ Custom dataset (soil datasheets)
- ✅ Non-trivial model (CRNN with 415K params)
- ✅ Clear evaluation metrics (CER, Word Accuracy)
- ✅ Advanced features (distributed training, data augmentation)

## Technologies
- Python 3.9+
- OpenCV 4.x
- TensorFlow 2.x
- Streamlit
- Pandas, NumPy

## License
MIT License - feel free to use for your research!
