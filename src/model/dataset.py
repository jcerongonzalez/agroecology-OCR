import tensorflow as tf
import pandas as pd
import numpy as np
import os

def load_dataset(csv_path, images_dir, img_width, img_height, batch_size=32, split='train'):
    """
    Loads the dataset from a CSV file.
    
    Args:
        csv_path: Path to labels.csv.
        images_dir: Directory containing images.
        img_width: Target image width.
        img_height: Target image height.
        batch_size: Batch size.
        split: 'train' or 'test' to filter data.
        
    Returns:
        A tf.data.Dataset object.
    """
    df = pd.read_csv(csv_path)
    df = df[df['split'] == split]
    
    filenames = df['filename'].values
    labels = df['label'].values.astype(str)
    
    # Create character mapping
    # For now, let's assume digits 0-9 and .
    vocab = "0123456789."
    char_to_num = layers.StringLookup(vocabulary=list(vocab), mask_token=None)
    
    def process_image(img_path):
        img = tf.io.read_file(images_dir + os.sep + img_path)
        img = tf.io.decode_jpeg(img, channels=1)
        img = tf.image.convert_image_dtype(img, tf.float32)
        img = tf.image.resize(img, [img_height, img_width])
        img = tf.transpose(img, perm=[1, 0, 2]) # Width, Height, Channels
        return img
    
    def process_label(label):
        label = tf.strings.unicode_split(label, input_encoding="UTF-8")
        label = char_to_num(label)
        return label
    
    dataset = tf.data.Dataset.from_tensor_slices((filenames, labels))
    
    def map_func(filename, label):
        return {"image": process_image(filename), "label": process_label(label)}
        
    dataset = dataset.map(map_func, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(buffer_size=tf.data.AUTOTUNE)
    
    return dataset, char_to_num
