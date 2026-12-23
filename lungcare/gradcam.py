"""Grad-CAM: which parts of the X-ray pushed the model towards Pneumonia.

The heatmap comes from the last convolution feature map (7x7 for MobileNetV2 at 224x224).
The pre-trained network sits inside our model as one layer, so we run the model in three
steps (layers before it, the network itself, layers after it) to reach that feature map.
"""
import numpy as np
import tensorflow as tf

BACKBONES = ("mobilenet", "efficientnet", "densenet")


def split_model(model):
    """(layers before the pre-trained network, the network, layers after it)."""
    for i, layer in enumerate(model.layers):
        if isinstance(layer, tf.keras.Model) and any(n in layer.name.lower() for n in BACKBONES):
            return model.layers[1:i], layer, model.layers[i + 1:]
    raise ValueError("Pre-trained backbone not found inside the classifier model.")


def make_gradcam_heatmap(model, image) -> np.ndarray:
    """image: (height, width, 3) array, pixels 0-255, already at the model's input size.
    Returns a heatmap (values 0-1) the size of the last conv feature map (7x7)."""
    before, base, after = split_model(model)
    x = tf.convert_to_tensor(image[np.newaxis, ...], dtype=tf.float32)
    for layer in before:
        x = layer(x, training=False)

    with tf.GradientTape() as tape:
        conv_out = base(x, training=False)
        tape.watch(conv_out)
        pred = conv_out
        for layer in after[:-1]:
            pred = layer(pred, training=False)
        dense = after[-1]
        score = (tf.matmul(pred, tf.convert_to_tensor(dense.kernel)) + tf.convert_to_tensor(dense.bias))[:, 0]
    grads = tape.gradient(score, conv_out)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.nn.relu(tf.reduce_sum(conv_out[0] * weights, axis=-1))
    max_val = tf.reduce_max(cam)
    if float(max_val) == 0.0:
        return np.zeros(cam.shape, dtype=np.float32)
    return (cam / max_val).numpy().astype(np.float32)
