# ASL Alphabet Recognition: CNN vs. Keypoint MLP

DS4420 Project 1 — classifying static American Sign Language (ASL) letters A–Z from images, comparing two approaches:

1. **CNN (Keras)** trained directly on cropped grayscale hand images.
2. **MLP built from scratch in NumPy** trained on 21 hand keypoints extracted with Google MediaPipe.

**Authors:** Aman Bhojwani, [Partner name]

## Results (held-out test set, 144 images, 26 classes)

| Model | Test images used | Accuracy | Macro F1 | Training time |
|---|---|---|---|---|
| CNN (all test images) | 144 | 0.528 | 0.483 | ~1,090 s |
| MLP (images where MediaPipe found a hand) | 119 | 0.824 | 0.788 | ~3 s |
| MLP (all test images, missed detections counted as wrong) | 144 | 0.681 | — | — |

Random guessing would score about 0.038. MediaPipe detected a hand in 82.6% of test images. Even after counting its missed detections as errors, the keypoint MLP outperforms the CNN while training in a fraction of the time, since 63 normalized keypoint values are a much more compact input than 16,384 pixels when only ~500 training images are available.

## Dataset

[`Francesco/sign-language-sokdr`](https://huggingface.co/datasets/Francesco/sign-language-sokdr) on Hugging Face (504 train / 72 validation / 144 test images, one hand per image with a bounding box). It downloads automatically when the notebook runs; no manual setup is needed.

## Method

**Preprocessing.** Each image is cropped to a square around the hand's bounding box, turning the object detection dataset into a classification dataset. The CNN gets a tight 128×128 grayscale crop; MediaPipe gets a looser RGB crop.

**CNN.** Three convolutional blocks (32, 64, 128 filters, 3×3 kernels, ReLU, 2×2 max pooling), a 128-unit dense layer with 50% dropout, and a softmax output. Training uses random rotation, translation, zoom and brightness augmentation, Adam (lr = 0.001), and early stopping on validation loss.

**Keypoint MLP.** MediaPipe's hand landmarker returns 21 (x, y, z) keypoints per hand. These are centered on the wrist and scaled by hand size, giving 63 features plus a bias term. The network (128 → 64 hidden units, ReLU, softmax output) is implemented entirely in NumPy, including the forward pass, backpropagation, dropout, and the Adam optimizer. Backpropagation is verified with a finite-difference gradient check before training, and training uses mini-batches with early stopping on validation loss.

## How to reproduce

The easiest way is Google Colab:

1. Open `asl_recognition.ipynb` in Colab (File → Upload notebook, or open it from GitHub).
2. Optional but recommended: Runtime → Change runtime type → GPU, which makes CNN training much faster.
3. Runtime → Run all.

The first cell installs `datasets` and `mediapipe`; the dataset and the MediaPipe hand model (`hand_landmarker.task`) download automatically.

To run locally instead:

```bash
pip install -r requirements.txt
jupyter notebook asl_recognition.ipynb
```

Random seeds are fixed (`np.random.seed(42)`, `keras.utils.set_random_seed(42)`), but CNN results can still vary slightly between machines and GPUs.

## Repository contents

| File | Description |
|---|---|
| `asl_recognition.ipynb` | Full pipeline: data loading, preprocessing, both models, evaluation and plots (saved with outputs) |
| `requirements.txt` | Python packages needed to run locally |
