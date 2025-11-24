import os
import sys
import tensorflow as tf

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from model.architecture import build_model

def main():
    img_width = 128
    img_height = 32
    vocab_size = 11 # 0-9 + .
    
    try:
        print("Building model...")
        model = build_model(img_width, img_height, vocab_size)
        model.summary()
        print("Model built successfully!")
        
    except Exception as e:
        print(f"Error building model: {e}")

if __name__ == "__main__":
    main()
