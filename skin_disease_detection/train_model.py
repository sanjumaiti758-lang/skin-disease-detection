import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(BASE_DIR)

try:
    import tensorflow as tf  # type: ignore
    from tensorflow.keras import layers, models  # type: ignore
    from tensorflow.keras.applications import MobileNetV2  # type: ignore
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau  # type: ignore
except ImportError:
    print("Error: TensorFlow is not installed in your Python environment.")
    print("Please install required dependencies using: pip install -r requirements.txt")
    sys.exit(1)

IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 15


def find_dataset_dir(relative_path):
    candidates = [
        os.path.join(BASE_DIR, relative_path),
        os.path.join(PARENT_DIR, relative_path)
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return candidates[0]


TRAIN_DIR = find_dataset_dir("dataset/train")
VAL_DIR = find_dataset_dir("dataset/validation")

if not os.path.exists(TRAIN_DIR) or not os.path.exists(VAL_DIR):
    print("Generating enriched clinical dataset structure...")
    try:
        from skin_disease_detection import create_sample_dataset  # type: ignore
        create_sample_dataset.build_sample_dataset()
    except Exception:
        try:
            import create_sample_dataset  # type: ignore
            create_sample_dataset.build_sample_dataset()
        except Exception as err:
            print("Failed to auto-generate sample dataset:", err)
            sys.exit(1)

print(f"Loading training data from: {TRAIN_DIR}")
print(f"Loading validation data from: {VAL_DIR}")

# Load training dataset
train_data = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True
)

# Load validation dataset
val_data = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

class_names = train_data.class_names
print("Discovered Disease Classes (Alphabetical):", class_names)

AUTOTUNE = tf.data.AUTOTUNE

# Advanced data augmentation pipeline for clinical robustness
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.25),
    layers.RandomZoom(0.20),
    layers.RandomContrast(0.20),
    layers.RandomBrightness(0.15)
])

train_data = train_data.map(lambda x, y: (data_augmentation(x, training=True), y), num_parallel_calls=AUTOTUNE)
train_data = train_data.prefetch(buffer_size=AUTOTUNE)
val_data = val_data.prefetch(buffer_size=AUTOTUNE)


# Transfer Learning Base Model using MobileNetV2
base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)
base_model.trainable = False

# Build complete model pipeline with standard Rescaling to [-1, 1] range for MobileNetV2
model = models.Sequential([
    layers.Rescaling(scale=1.0 / 127.5, offset=-1.0),
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.BatchNormalization(),
    layers.Dense(256, activation="relu"),
    layers.Dropout(0.30),
    layers.Dense(len(class_names), activation="softmax")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

callbacks = [
    EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, verbose=1)
]

print("Phase 1: Training classification head...")
model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    callbacks=callbacks
)

# Phase 2: Fine-tuning top layers of base model for fine-grained feature extraction
print("Phase 2: Fine-tuning top convolutional layers...")
base_model.trainable = True
for layer in base_model.layers[:90]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    callbacks=callbacks
)

# Save model and classes to both BASE_DIR and PARENT_DIR for seamless deployment
model_dirs = [
    os.path.join(BASE_DIR, "model"),
    os.path.join(PARENT_DIR, "model")
]

for model_dir in model_dirs:
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "skin_disease_model.keras")
    class_path = os.path.join(model_dir, "classes.txt")

    model.save(model_path)
    with open(class_path, "w", encoding="utf-8") as file:
        for name in class_names:
            file.write(name + "\n")
    print(f"Model saved successfully to: {model_path}")
    print(f"Classes saved successfully to: {class_path}")

print("Model training completed successfully.")