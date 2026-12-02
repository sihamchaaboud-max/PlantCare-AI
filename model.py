import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2
from config import IMG_SIZE

def build_augmentation():
    return tf.keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.15),
        layers.RandomZoom(0.2),
        layers.RandomContrast(0.2),
        layers.RandomBrightness(0.2, value_range=(0, 255)),
    ], name="augmentation")

def build_model(num_classes, use_augmentation=True):
    base = MobileNetV2(input_shape=IMG_SIZE + (3,), include_top=False,
                       weights="imagenet", name="mobilenetv2_base")
    base.trainable = False   # phase 1 : base gelée

    head = tf.keras.Sequential([
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation="softmax"),
    ], name="head")

    inputs = layers.Input(IMG_SIZE + (3,))
    x = build_augmentation()(inputs) if use_augmentation else inputs
    x = layers.Rescaling(1 / 127.5, offset=-1, name="rescale")(x)   # 0-255 -> [-1, 1]
    x = base(x, training=False)
    outputs = head(x)
    return Model(inputs, outputs, name="plantcare"), base, head