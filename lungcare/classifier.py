"""Pneumonia classifier (MobileNetV2): loads the model and gives the pneumonia score.
The heatmap is made in gradcam.py."""
import numpy as np
import tensorflow as tf

from . import config


def preprocess(pil_img, size=config.IMG_SIZE):
    """PIL picture -> (1, size, size, 3) array of raw 0-255 pixels, resized exactly like in training.
    The model scales the pixels itself."""
    arr = np.asarray(pil_img.convert("RGB"), dtype=np.float32)
    if config.load_antialias():
        arr = tf.round(tf.image.resize(arr, (size, size), antialias=True)).numpy()
    else:
        arr = tf.image.resize(arr, (size, size)).numpy()
    return arr[None, ...]


class Classifier:
    """Loads pneumonia_model.keras once and answers: how likely is pneumonia?"""

    def __init__(self, path=config.CLASSIFIER_PATH):
        self.model = tf.keras.models.load_model(str(path), compile=False)
        self.size = int(self.model.input_shape[1])

    def predict(self, pil_img):
        """Probability of pneumonia (0-1) for one PIL picture. This is the score the app shows."""
        return float(self.model.predict_on_batch(preprocess(pil_img, self.size))[0, 0])
