"""
Cat vs Dog Image Classification Model
- Trains a CNN on the training set
- Evaluates on the test set
- Saves the trained model
- Tests prediction on a sample image
"""

import os
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array

# ─── Paths ───────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.join(BASE_DIR, 'dataset', 'training_set')
TEST_DIR = os.path.join(BASE_DIR, 'dataset', 'test_set')
MODEL_PATH = os.path.join(BASE_DIR, 'cat_dog_model.h5')

# ─── Constants ───────────────────────────────────────────────────────────────
IMG_SIZE = (150, 150)
BATCH_SIZE = 32
EPOCHS = 5

# ─── Data Generators ────────────────────────────────────────────────────────
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

test_datagen = ImageDataGenerator(rescale=1.0 / 255)

print("=" * 60)
print("Loading training data...")
train_data = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary'
)

print("\nLoading test data...")
test_data = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=False
)

print(f"\nClass indices: {train_data.class_indices}")
print(f"Training samples: {train_data.samples}")
print(f"Test samples:     {test_data.samples}")
print("=" * 60)

# ─── Model Architecture ─────────────────────────────────────────────────────
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(150, 150, 3)),
    MaxPooling2D(2, 2),

    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    Flatten(),
    Dense(512, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print("\nModel Summary:")
model.summary()

# ─── Training ────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print(f"Training for {EPOCHS} epochs...")
print("=" * 60)

history = model.fit(
    train_data,
    epochs=EPOCHS,
    validation_data=test_data,
    verbose=1
)

# ─── Evaluation ──────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("Evaluating on test set...")
test_loss, test_accuracy = model.evaluate(test_data, verbose=1)
print(f"\n  Test Loss:     {test_loss:.4f}")
print(f"  Test Accuracy: {test_accuracy:.4f} ({test_accuracy * 100:.2f}%)")
print("=" * 60)

# ─── Save Model ──────────────────────────────────────────────────────────────
model.save(MODEL_PATH)
print(f"\nModel saved to: {MODEL_PATH}")

# ─── Test Prediction on a Sample Image ───────────────────────────────────────
print("\n" + "=" * 60)
print("Running sample predictions...")
print("=" * 60)

class_labels = {v: k for k, v in train_data.class_indices.items()}

# Grab one cat and one dog image for testing
sample_cat_dir = os.path.join(TEST_DIR, 'cats')
sample_dog_dir = os.path.join(TEST_DIR, 'dogs')

test_images = []
if os.listdir(sample_cat_dir):
    test_images.append(('cat', os.path.join(sample_cat_dir, os.listdir(sample_cat_dir)[0])))
if os.listdir(sample_dog_dir):
    test_images.append(('dog', os.path.join(sample_dog_dir, os.listdir(sample_dog_dir)[0])))

for true_label, img_path in test_images:
    img = load_img(img_path, target_size=IMG_SIZE)
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array, verbose=0)[0][0]
    predicted_label = class_labels[int(round(prediction))]
    confidence = prediction if prediction > 0.5 else 1 - prediction

    status = "✅" if predicted_label == true_label else "❌"
    print(f"  {status} Image: {os.path.basename(img_path)}")
    print(f"     True: {true_label} | Predicted: {predicted_label} | Confidence: {confidence:.2%}")

# ─── Training Summary ───────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("Training History (per epoch):")
print("-" * 60)
print(f"{'Epoch':<8}{'Train Loss':<14}{'Train Acc':<14}{'Val Loss':<14}{'Val Acc':<14}")
print("-" * 60)
for i in range(EPOCHS):
    print(f"{i+1:<8}{history.history['loss'][i]:<14.4f}{history.history['accuracy'][i]:<14.4f}"
          f"{history.history['val_loss'][i]:<14.4f}{history.history['val_accuracy'][i]:<14.4f}")
print("=" * 60)
print("\nDone! 🎉")