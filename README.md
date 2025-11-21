# ImageClassifierApp
This repository contains a simple Convolutional Neural Network (CNN) implemented in PyTorch to recognize handwritten digits from the MNIST dataset. It includes scripts to **train the model** and **predict digits** from image files.

---

## Demo Video

You can watch a demonstration of the project here:
[MNIST PyTorch Demo](https://drive.google.com/file/d/16TMs7gfGv3tPHIBrZBLqEJNgpKah5wOz/view?usp=drive_link)

---

## Files

* **`pytorch_mnist.py`** – Trains a small CNN on the MNIST dataset and saves the model to `pytorch_mnist.pth`.
* **`predict_image.py`** – Loads the saved model and predicts the digit from a given image (PNG, JPG, etc.).
* **`requirements.txt`** – Required Python packages: `torch`, `torchvision`, `Pillow`.

---

## Setup

1. Clone the repository:

```bash
git clone <repository-url>
cd <repository-folder>
```

2. Install dependencies:

```bash
pip install torch torchvision Pillow
```

3. Make sure you have a sample image for prediction (e.g., `sample_digit.png`).

---

## Usage

### Train the model

Run the training script to train the CNN and save the model:

```bash
python pytorch_mnist.py
```

The model will be saved as `pytorch_mnist.pth`.

### Predict a digit

Run the prediction script with an image path:

```bash
python predict_image.py sample_digit.png
```
