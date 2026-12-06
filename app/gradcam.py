import numpy as np
import tensorflow as tf
import matplotlib
from PIL import Image


def make_gradcam(model, batch, class_index=None):
    """batch : (1, H, W, 3) en 0-255. Retourne une heatmap (h, w) entre 0 et 1."""
    rescale = model.get_layer("rescale")
    base = model.get_layer("mobilenetv2_base")
    head = model.get_layer("head")

    x = rescale(tf.convert_to_tensor(batch))
    with tf.GradientTape() as tape:
        conv_out = base(x, training=False)
        tape.watch(conv_out)
        preds = head(conv_out, training=False)
        if class_index is None:
            class_index = int(tf.argmax(preds[0]))
        score = preds[:, class_index]

    grads = tape.gradient(score, conv_out)
    weights = tf.reduce_mean(grads, axis=(1, 2))                       # (1, C)
    cam = tf.reduce_sum(conv_out * weights[:, None, None, :], axis=-1)[0]
    cam = tf.nn.relu(cam)
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    return cam.numpy()


def overlay_heatmap(image: Image.Image, heatmap: np.ndarray, alpha=0.45):
    img = image.convert("RGB")
    hm = Image.fromarray(np.uint8(255 * heatmap)).resize(img.size, Image.BILINEAR)
    colored = matplotlib.colormaps["jet"](np.array(hm) / 255.0)[..., :3]
    colored = Image.fromarray(np.uint8(colored * 255))
    return Image.blend(img, colored, alpha)