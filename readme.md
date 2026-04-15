# Cat & Dog Image Classification Model

This project is a deep learning setup designed to classify images of cats and dogs using TensorFlow & Keras. It contains scripts to train a Convolutional Neural Network (CNN) on a dataset of images and then use the trained model to sort new, unseen bulk image data into organized folders.

## Setup Instructions

1. Ensure you have Python 3.10+ active.
2. Initialize and activate your virtual environment:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```
3. Install the required dependencies:
   ```bash
   pip install tensorflow numpy Pillow scipy
   ```

## 1. Organizing Your Dataset

Before you start training the model, you need to structure your initial training data correctly inside the `dataset` folder:

```
dataset/
├── training_set/
│   ├── cats/    # Thousands of cat pictures for training
│   └── dogs/    # Thousands of dog pictures for training
└── test_set/
    ├── cats/    # Example cat pictures for validating accuracy
    └── dogs/    # Example dog pictures for validating accuracy
```

## 2. Train the Model

Run the main file to train the model from scratch on the dataset:

```bash
python prduction_model.py
```
**What this does:**
- It loads all the images from your `dataset` folder.
- It trains a 3-layer Convolutional Neural Network for 5 epochs.
- It tests your dataset and prints the accuracy percentage.
- It outputs a compiled machine learning model file named `cat_dog_model.h5`.

## 3. Bulk Predictive Sorting

Once you have a fully trained `cat_dog_model.h5` model, you can use it to automatically sort any random internet pictures you download! 

1. Drop your random, untested images into the `random_images` folder.
2. Run the bulk sorting script:
   ```bash
   python bulk_sort.py
   ```
3. The script will use the model to predict every single image, automatically copying all cats over to a `predicted_cats` folder, and moving all dogs to a `predicted_dogs` folder.

## Authors
* M. Muzammil
