import os
import json
import tensorflow as tf
from tensorflow.keras import layers, models

# ----------------------------
# Configuration
# ----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "dataset", "registered_faces")
MODEL_PATH = os.path.join(BASE_DIR, "models", "face_model.keras")
LABEL_MAP_PATH = os.path.join(BASE_DIR, "label_map.json")

IMG_SIZE = (224, 224)
BATCH_SIZE = 8
EPOCHS = 20

# ----------------------------
# Create Models Folder
# ----------------------------
if not os.path.exists("models"):
    os.makedirs("models")

# ----------------------------
# Check Dataset
# ----------------------------
print("Dataset Path:", DATA_DIR)

if not os.path.exists(DATA_DIR):
    raise FileNotFoundError(
        f"Dataset folder not found:\n{DATA_DIR}"
    )

print("Classes Found:")
print(os.listdir(DATA_DIR))

# ----------------------------
# Load Dataset
# ----------------------------
dataset = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True
)

class_names = dataset.class_names

print("\nDetected Classes:")
print(class_names)

# Save Label Mapping
label_map = {i: name for i, name in enumerate(class_names)}

with open(LABEL_MAP_PATH, "w") as f:
    json.dump(label_map, f, indent=4)

print("\nLabel Map Saved")

# ----------------------------
# Normalize Images
# ----------------------------
normalization_layer = layers.Rescaling(1./255)

dataset = dataset.map(
    lambda x, y: (normalization_layer(x), y)
)

# ----------------------------
# CNN Model
# ----------------------------
model = models.Sequential([

    layers.Conv2D(
        32,
        (3,3),
        activation='relu',
        input_shape=(224,224,3)
    ),
    layers.MaxPooling2D(),

    layers.Conv2D(
        64,
        (3,3),
        activation='relu'
    ),
    layers.MaxPooling2D(),

    layers.Conv2D(
        128,
        (3,3),
        activation='relu'
    ),
    layers.MaxPooling2D(),

    layers.Flatten(),

    layers.Dense(
        128,
        activation='relu'
    ),

    layers.Dropout(0.5),

    layers.Dense(
        len(class_names),
        activation='softmax'
    )
])

# ----------------------------
# Compile Model
# ----------------------------
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# ----------------------------
# Train
# ----------------------------
print("\nTraining Started...\n")

history = model.fit(
    dataset,
    epochs=EPOCHS
)

# ----------------------------
# Save Model
# ----------------------------
model.save(MODEL_PATH)

print("\nModel Saved Successfully")
print("Location:", MODEL_PATH)