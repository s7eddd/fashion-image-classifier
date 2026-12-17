"""Baselines and a compact CNN in Keras."""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def augmenter():
    return keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomTranslation(0.08, 0.08, fill_mode="constant"),
        layers.RandomZoom(0.08, fill_mode="constant"),
    ], name="augment")


def build_mlp(n_classes=10):
    return keras.Sequential([
        layers.Input((28, 28, 1)),
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(128, activation="relu"),
        layers.Dense(n_classes),
    ], name="mlp")


def conv_block(x, filters, dropout):
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D()(x)
    return layers.Dropout(dropout)(x)


def build_cnn(n_classes=10, augment=True):
    inp = layers.Input((28, 28, 1))
    x = augmenter()(inp) if augment else inp
    x = conv_block(x, 32, 0.2)
    x = conv_block(x, 64, 0.3)
    x = layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(n_classes)(x)  # logits; softmax applied later
    return keras.Model(inp, out, name="cnn")


def compile_model(model, lr, steps_per_epoch, epochs):
    schedule = keras.optimizers.schedules.CosineDecay(lr, steps_per_epoch * epochs)
    model.compile(optimizer=keras.optimizers.Adam(schedule),
                  loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=["accuracy"])
    return model
