import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.utils.class_weight import compute_class_weight

# =====================================
# 1. PROJECT SETTINGS
# =====================================

DATASET_PATH = "colored_images"
MODEL_PATH = "models"
RESULTS_PATH = "results"

IMG_SIZE = (224, 224)
BATCH_SIZE = 8
EPOCHS = 10
SEED = 42

os.makedirs(MODEL_PATH, exist_ok=True)
os.makedirs(RESULTS_PATH, exist_ok=True)

tf.keras.utils.set_random_seed(SEED)

print("Starting Diabetic Retinopathy Training...")

# =====================================
# 2. DATA PREPROCESSING
# =====================================

train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=0.20,
    rotation_range=15,
    zoom_range=0.1,
    horizontal_flip=True
)

val_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=0.20
)

train_data = train_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training",
    seed=SEED
)

val_data = val_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation",
    seed=SEED,
    shuffle=False
)

NUM_CLASSES = len(train_data.class_indices)

print("\nClass Labels:", train_data.class_indices)
print("Training Images:", train_data.samples)
print("Validation Images:", val_data.samples)

# =====================================
# 3. CLASS WEIGHTS
# =====================================

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(train_data.classes),
    y=train_data.classes
)

class_weights = dict(enumerate(class_weights))

print("\nClass Weights:", class_weights)

# =====================================
# 4. LOAD MOBILENETV2
# =====================================

print("\nLoading MobileNetV2...")

base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

base_model.trainable = False

# =====================================
# 5. BUILD CLASSIFICATION MODEL
# =====================================

x = base_model.output

x = GlobalAveragePooling2D()(x)
x = Dropout(0.3)(x)
output = Dense(NUM_CLASSES, activation="softmax")(x)

model = Model(
    inputs=base_model.input,
    outputs=output
)

model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# =====================================
# 6. CALLBACKS
# =====================================

callbacks = [

    EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    ),

    ModelCheckpoint(
        os.path.join(MODEL_PATH, "best_model.keras"),
        monitor="val_loss",
        save_best_only=True
    ),

    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.2,
        patience=2,
        min_lr=0.000001
    )
]

# =====================================
# 7. TRAIN MODEL
# =====================================

print("\nModel Training Started...\n")

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks
)

# =====================================
# 8. SAVE FINAL MODEL
# =====================================

model.save(
    os.path.join(MODEL_PATH, "final_model.keras")
)

print("\nModel Saved Successfully!")

# =====================================
# 9. SAVE ACCURACY GRAPH
# =====================================

plt.figure(figsize=(10, 5))

plt.plot(history.history["accuracy"], label="Training Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")

plt.title("MobileNetV2 Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.grid()

plt.savefig(
    os.path.join(RESULTS_PATH, "accuracy.png")
)

plt.close()

# =====================================
# 10. SAVE LOSS GRAPH
# =====================================

plt.figure(figsize=(10, 5))

plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")

plt.title("MobileNetV2 Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.grid()

plt.savefig(
    os.path.join(RESULTS_PATH, "loss.png")
)

plt.close()

# =====================================
# 11. FINAL RESULTS
# =====================================

print("\n================================")
print("TRAINING COMPLETED!")
print("================================")

print("Best Model: models/best_model.keras")
print("Final Model: models/final_model.keras")
print("Accuracy Graph: results/accuracy.png")
print("Loss Graph: results/loss.png")

print("\nAll training results saved successfully!")
