# predict_image.py 
"""
Load saved PyTorch model 'pytorch_mnist.pth' and predict the digit in an image file.
Usage:
    python predict_image.py path/to/image.png

The image can be a hand-drawn digit (PNG, JPG). The script:
- loads the image
- converts to grayscale
- resizes to 28x28
- inverts colors if needed (so digit is white on black background like MNIST)
- normalizes with MNIST mean/std
- runs model and prints predicted digit
"""

import sys
import os
from PIL import Image, ImageOps
import torch
import torch.nn as nn
from torchvision import transforms
import numpy as np

MODEL_PATH = "pytorch_mnist.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Model definition must match the trained model
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32*7*7, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.fc(x)
        return x

def load_model(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found: {path}. Please run the training script first.")
    model = SimpleCNN().to(DEVICE)
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    model.eval()
    return model

# Preprocess image to match MNIST
def preprocess_image(img_path):
    img = Image.open(img_path).convert("L")  # convert to grayscale
    # Resize while keeping a bit of margin; then we'll center-crop to 28x28
    # Many hand-drawn images are larger; we'll resize to 28x28 directly for simplicity
    img = img.resize((28, 28), Image.Resampling.LANCZOS)  # <-- fixed here

    # Convert to numpy array
    arr = np.array(img).astype(np.float32)

    # Decide if we need to invert: MNIST digits are white (bright) on black background.
    # If the image background is white (average high), and digit is dark, invert.
    # We'll check mean pixel value: if mean > 127 => likely white background -> invert.
    mean_val = arr.mean()
    if mean_val > 127:
        arr = 255 - arr  # invert

    # Normalize to 0..1 then standardize with MNIST mean/std
    arr = arr / 255.0
    mean = 0.1307
    std = 0.3081
    arr = (arr - mean) / std

    # Convert to tensor shape [1, 1, 28, 28]
    tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).float()
    return tensor

def predict(model, tensor):
    with torch.no_grad():
        tensor = tensor.to(DEVICE)
        output = model(tensor)
        probs = torch.softmax(output, dim=1)
        pred = probs.argmax(dim=1).item()
        confidence = probs.max().item()
    return pred, confidence

def main():
    if len(sys.argv) < 2:
        print("Usage: python predict_image.py path/to/image.png")
        return
    img_path = sys.argv[1]
    if not os.path.exists(img_path):
        print("Image file not found:", img_path)
        return

    model = load_model(MODEL_PATH)
    tensor = preprocess_image(img_path)
    pred, conf = predict(model, tensor)
    print(f"Predicted Digit: {pred}   (confidence: {conf*100:.1f}%)")

if __name__ == "__main__":
    main()
