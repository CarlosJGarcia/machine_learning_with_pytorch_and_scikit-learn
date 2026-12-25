# Chapter 11 Tracker

| File | Description | Libraries |
|------|-------------|-------|
| 11-01.py | Loads and splits MNIST, trains the MLP for 50 epochs and tests it (94.5% accuracy) and plots loss and accuracy curves | SKLearn, NumPy, Matplotlib |
| neuralnet.py | From scratch 2-layer MLP with one-hot encoding, sigmoid activation, forward pass and manual backpropagation | NumPy |

---
### MLP (Multilayer Perceptron) and MNIST (Modified National Institute of Standards and Technology)

This is the canonical MLP with 2 layers (1 hidden layer and 1 output layer). The convention is not to count the input layer as a layer.

Layers:
- Input
- 1 hidden layer
- 1 output layer


| Topic | Implementation |
|---------|----------|
| Download & split the MNIST dataset | Python + scikit-learn |
| MLP implementation, training, and inference | Python + NumPy |
| Visualization (digits, loss/accuracy curves, errors) | Python + Matplotlib |