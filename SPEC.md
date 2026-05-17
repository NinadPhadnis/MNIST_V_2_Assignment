# SPEC.md — MNIST Fully-Connected Classifier

> **Status:** SKELETON — fill in every `<!-- TODO -->` section before implementation begins.
> Remove this banner when the spec is complete and reviewed.

---

## 1. Goal

Build a fully connected network for MNIST classification of digits between 0 and 9 (Handwriten)

---

## 2. Architecture

Input (28x28) -> Linear (128, ReLU) -> Linear (64,ReLU) -> Output (10)

---

## 3. Constraints

Use Pytorch only
Available Python version


---

## 4. Data

MNIST from torchvision. Normalize mean =0.1307 std of 0.3081. From the 60,000 MNIST training images: first 50,000 used exclusively by train.py, remaining 10,000 used exclusively by validation.py. Do not use the 10,000 images in validation from train or test. For test use MNIST 10000 images.
---

## 5. Training Pipeline

loss = CrossEntropyLoss. Optimizer by = Adam, Batch size =32 and random seed =42, epoch=3, learning rate=0.001

---

## 9. Acceptance Criteria

validation accuracy = 90% above, reported epoch by epoch

## 10. Output Files

model.py       — network architecture class
data.py        — MNIST DataLoader factory
train.py       — training 
validation.py - validation loop entry point
results.md file and a PNG image (Image.png) with train, test and validation curves in most user preferred way
tests/test_model.py — pytest unit tests -->

---


