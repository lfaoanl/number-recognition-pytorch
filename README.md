# Number Detection (CNN + PyTorch)

I created this project as part of an AI course. It is a small interactive tool where you can generate training data by drawing digits and then train a neural network to recognize them.

The goal of this project is to understand how image classification works using PyTorch, CNNs, and custom datasets.

---

## 🧠 What this project does

With this tool you can:

- Draw handwritten digits in a canvas (OpenCV)
- Generate and save training data
- Train a neural network on the dataset
- Evaluate the model performance
- Test predictions on new drawings

---

## 🏗️ Model

The model is a **Convolutional Neural Network (CNN)** built with PyTorch.

It uses:

- Conv2D layers for feature extraction
- MaxPooling for downsampling
- Fully connected layers for classification
- CrossEntropyLoss for training

The model predicts digits from **0 to 9**.

---

## 📊 Data format

Images are:

- Grayscale
- Resized to a fixed resolution (e.g. 48x32)
- Normalized to values between 0 and 1

Labels are extracted from filenames, for example:

```
data3_0.png: label = 3
```

---

## 🎨 Features

- Interactive drawing canvas (OpenCV)
- Live image preprocessing pipeline
- Training with batch loading (PyTorch DataLoader)
- Evaluation with accuracy and loss tracking
- Softmax-based probability output
- Visualization of predictions in UI

---

## 🧪 Prediction output

The model returns probabilities for each class (digit):


[0.02, 0.01, 0.03, 0.91, 0.02, ...]


You can interpret this as:

- Class 3 -> 91% confidence

---

## 🚀 How to run

To run the program and open the GUI

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements
cd src
python main.py
```

## 📌 Tech stack
- Python
- PyTorch
- OpenCV
- NumPy


## 🎯 Goal

The main goal of this project is to learn:

How CNNs process images
How datasets are built from scratch
How training and evaluation loops work in PyTorch
How predictions are interpreted using softmax


## ⚠️ Notes

- Input images must match training resolution (`resize_image.py` will handle that)
- Model performance depends on dataset quality
- Preprocessing must be identical for training and inference

## 📷 Example

### 1. Start screen

This is the initial screen of the application. From here, you can draw digits on the canvas, clear the input, or start training the neural network using your generated dataset.
![](docs/base.png)

### 2. Prediction result
Here you can see the model’s prediction after processing the drawn image. In the bottom-right corner, the neural network’s “view” of the input is displayed, showing how the model interprets the image before classification.
![](docs/eight.png)

### 3. Ambiguous digit prediction
This example shows a digit that can be interpreted in multiple ways. The model assigns probabilities across several classes, in this case the model does not produce a dominant class prediction, indicating uncertainty in its learned feature representation. A better training dataset might be needed.
![](docs/notsure.png)

