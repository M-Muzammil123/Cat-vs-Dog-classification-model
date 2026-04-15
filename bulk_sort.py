import os
import shutil
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array

# ─── Configuration ──────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'cat_dog_model.h5')

# Define your folders here
UNCLASSIFIED_DIR = os.path.join(BASE_DIR, 'random_images')  # Put random bulk images here
OUTPUT_CATS_DIR = os.path.join(BASE_DIR, 'predicted_cats')        # Cats go here
OUTPUT_DOGS_DIR = os.path.join(BASE_DIR, 'predicted_dogs')        # Dogs go here

IMG_SIZE = (150, 150)

def setup_directories():
    """Creates the necessary directories if they don't exist."""
    print("Checking directories...")
    for directory in [UNCLASSIFIED_DIR, OUTPUT_CATS_DIR, OUTPUT_DOGS_DIR]:
        if not os.path.exists(directory):
            os.makedirs(directory)
            print(f"  -> Created directory: {directory}")

def predict_and_sort():
    """Predicts unclassified images and sorts them into respective output folders."""
    if not os.path.exists(MODEL_PATH):
        print(f"\n❌ Error: Model not found at '{MODEL_PATH}'.")
        print("Please wait for your 'prduction_model.py' training to finish first!")
        return

    images_to_predict = [f for f in os.listdir(UNCLASSIFIED_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    if not images_to_predict:
        print(f"\n📂 No images found in '{UNCLASSIFIED_DIR}'.")
        print("Please copy some random cat and dog images into that folder and run this script again.")
        return

    print("\nLoading trained model... (this might take a few seconds)")
    model = load_model(MODEL_PATH)
    
    print(f"\nStarting predictions on {len(images_to_predict)} bulk images...\n")
    print("-" * 60)

    moved_cats = 0
    moved_dogs = 0

    for filename in images_to_predict:
        img_path = os.path.join(UNCLASSIFIED_DIR, filename)
        
        try:
            # Load and preprocess the image (scaling pixel values to 0-1)
            img = load_img(img_path, target_size=IMG_SIZE)
            img_array = img_to_array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0) # Add batch dimension: (1, 150, 150, 3)
            
            # Predict
            prediction = model.predict(img_array, verbose=0)[0][0]
            
            # In binary crossentropy, cats are 0 and dogs are 1
            if prediction < 0.5:
                label = "Cat"
                confidence = 1 - prediction
                dest_dir = OUTPUT_CATS_DIR
                moved_cats += 1
            else:
                label = "Dog"
                confidence = prediction
                dest_dir = OUTPUT_DOGS_DIR
                moved_dogs += 1
                
            # Copy image to the correct folder
            dest_path = os.path.join(dest_dir, filename)
            shutil.copy(img_path, dest_path)
            
            # Display status
            icon = "🐱" if label == "Cat" else "🐶"
            print(f"{icon} {filename:<30} -> {label:<5} (Confidence: {confidence:.2%})")

        except Exception as e:
            print(f"⚠️  Warning: Failed to process {filename}. Error: {e}")

    print("-" * 60)
    print("\n🎉 Bulk Prediction and Sorting Complete!")
    print(f"Total Cats saved to '{OUTPUT_CATS_DIR}'  : {moved_cats}")
    print(f"Total Dogs saved to '{OUTPUT_DOGS_DIR}'  : {moved_dogs}")
    print("=" * 60)

if __name__ == "__main__":
    setup_directories()
    predict_and_sort()
