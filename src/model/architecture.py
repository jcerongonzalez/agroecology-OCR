import tensorflow as tf
from tensorflow.keras import layers, models, backend as K

def build_model(img_width, img_height, vocab_size):
    """
    Builds a CRNN model for handwriting recognition.
    
    Args:
        img_width: Width of input image (fixed or max).
        img_height: Height of input image.
        vocab_size: Number of unique characters in the vocabulary (including blank).
        
    Returns:
        A Keras model.
    """
    
    # Input
    input_img = layers.Input(shape=(img_width, img_height, 1), name="image", dtype="float32")
    
    # CNN Layers
    # First conv block
    x = layers.Conv2D(32, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same", name="Conv1")(input_img)
    x = layers.MaxPooling2D((2, 2), name="pool1")(x)
    
    # Second conv block
    x = layers.Conv2D(64, (3, 3), activation="relu", kernel_initializer="he_normal", padding="same", name="Conv2")(x)
    x = layers.MaxPooling2D((2, 2), name="pool2")(x)
    
    # We have now downsampled by 4x.
    # New shape: (width // 4, height // 4, 64)
    
    # Reshape for RNN
    # We want to treat the width as the time dimension.
    # Shape becomes (batch, time, features)
    new_shape = ((img_width // 4), (img_height // 4) * 64)
    x = layers.Reshape(target_shape=new_shape, name="reshape")(x)
    
    x = layers.Dense(64, activation="relu", name="dense1")(x)
    x = layers.Dropout(0.2)(x)
    
    # RNN Layers
    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True, dropout=0.25))(x)
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=True, dropout=0.25))(x)
    
    # Output Layer
    # +1 for the CTC blank symbol
    output = layers.Dense(vocab_size + 1, activation="softmax", name="dense2")(x)
    
    # Define the model
    model = models.Model(inputs=input_img, outputs=output, name="ocr_model")
    
    # Optimizer
    opt = tf.keras.optimizers.Adam()
    
    model.compile(optimizer=opt)
    return model

def ctc_loss(y_true, y_pred):
    """
    CTC loss function.
    """
    batch_len = tf.cast(tf.shape(y_true)[0], dtype="int64")
    input_length = tf.cast(tf.shape(y_pred)[1], dtype="int64")
    label_length = tf.cast(tf.shape(y_true)[1], dtype="int64")

    input_length = input_length * tf.ones(shape=(batch_len, 1), dtype="int64")
    label_length = label_length * tf.ones(shape=(batch_len, 1), dtype="int64")

    loss = K.ctc_batch_cost(y_true, y_pred, input_length, label_length)
    return loss
