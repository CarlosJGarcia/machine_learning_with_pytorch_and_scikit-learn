import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.datasets import fetch_openml                       # Imports scikit-learn's loader for OpenML datasets

from neuralnet import NeuralNetMLP, int_to_onehot


# ==========================================
# 1. Load & Prepare MNIST Dataset
# ML convention: uppercase = 2D, lowercase = 1D
# ==========================================
X, y = fetch_openml('mnist_784', version=1, return_X_y=True)    # Downloads MNIST 70,000 28×28 b/w images (28x28 = 784 pixels/image)
X = X.values                                                    # NumPy 2D array (70000, 784) with the images
y = y.astype(int).values                                        # NumPy 1D vector (70000, ) with the labels

# Normalize pixels from [0, 255] to [-1, 1]
X = ((X / 255.0) - 0.5) * 2.0

# Split into 55,000 training, 5,000 validation, and 10,000 test examples
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=10000, random_state=123, stratify=y
)
X_train, X_valid, y_train, y_valid = train_test_split(
    X_temp, y_temp, test_size=5000, random_state=123, stratify=y_temp
)

print(f"Train: {X_train.shape} | Valid: {X_valid.shape} | Test: {X_test.shape}")


# ==========================================
# 2. Mini-Batch Generator, Loss & Accuracy
# ==========================================
def minibatch_generator(X, y, minibatch_size):
    indices = np.arange(X.shape[0])
    np.random.shuffle(indices)
    for start_idx in range(0, indices.shape[0] - minibatch_size + 1, minibatch_size):
        batch_idx = indices[start_idx:start_idx + minibatch_size]
        yield X[batch_idx], y[batch_idx]


def compute_mse_and_acc(nnet, X, y, num_labels=10, minibatch_size=100):
    mse, correct_pred, num_examples = 0.0, 0, 0
    minibatch_gen = minibatch_generator(X, y, minibatch_size)
    for i, (features, targets) in enumerate(minibatch_gen):
        _, probas = nnet.forward(features)
        predicted_labels = np.argmax(probas, axis=1)
        onehot_targets = int_to_onehot(targets, num_labels=num_labels)
        loss = np.mean((onehot_targets - probas) ** 2)
        correct_pred += (predicted_labels == targets).sum()
        num_examples += targets.shape[0]
        mse += loss
    mse = mse / (i + 1)
    acc = correct_pred / num_examples
    return mse, acc


# ==========================================
# 3. Training Loop
# ==========================================
def train(model, X_train, y_train, X_valid, y_valid, num_epochs,
          minibatch_size=100, learning_rate=0.1):
    epoch_loss = []
    epoch_train_acc = []
    epoch_valid_acc = []

    for e in range(num_epochs):
        minibatch_gen = minibatch_generator(X_train, y_train, minibatch_size)
        for X_train_mini, y_train_mini in minibatch_gen:
            # Compute outputs
            a_h, a_out = model.forward(X_train_mini)

            # Compute gradients
            d_loss__d_w_out, d_loss__d_b_out, d_loss__d_w_h, d_loss__d_b_h = (
                model.backward(X_train_mini, a_h, a_out, y_train_mini)
            )

            # Update weights
            model.weight_h -= learning_rate * d_loss__d_w_h
            model.bias_h -= learning_rate * d_loss__d_b_h
            model.weight_out -= learning_rate * d_loss__d_w_out
            model.bias_out -= learning_rate * d_loss__d_b_out

        # Epoch logging
        train_mse, train_acc = compute_mse_and_acc(
            model, X_train, y_train, minibatch_size=minibatch_size
        )
        valid_mse, valid_acc = compute_mse_and_acc(
            model, X_valid, y_valid, minibatch_size=minibatch_size
        )
        train_acc, valid_acc = train_acc * 100, valid_acc * 100
        epoch_train_acc.append(train_acc)
        epoch_valid_acc.append(valid_acc)
        epoch_loss.append(train_mse)

        print(
            f"Epoch: {e+1:03d}/{num_epochs:03d} "
            f"| Train MSE: {train_mse:.2f} "
            f"| Train Acc: {train_acc:.2f}% "
            f"| Valid Acc: {valid_acc:.2f}%"
        )

    return epoch_loss, epoch_train_acc, epoch_valid_acc


# ==========================================
# 4. Instantiate, Train & Evaluate
# ==========================================
model = NeuralNetMLP(num_features=28 * 28, num_hidden=50, num_classes=10)

init_mse, init_acc = compute_mse_and_acc(model, X_valid, y_valid)
print(f"Initial valid MSE: {init_mse:.2f} | Initial valid accuracy: {init_acc*100:.1f}%\n")

np.random.seed(123)  # For reproducible training-set shuffling
epoch_loss, epoch_train_acc, epoch_valid_acc = train(
    model,
    X_train,
    y_train,
    X_valid,
    y_valid,
    num_epochs=50,
    minibatch_size=100,
    learning_rate=0.1,
)

test_mse, test_acc = compute_mse_and_acc(model, X_test, y_test)
print(f"\nTest MSE: {test_mse:.4f} | Test accuracy: {test_acc*100:.2f}%")


# ==========================================
# 5. Save Evaluation Plots (Figures 11.7 & 11.8)
# ==========================================
out_dir = os.path.dirname(os.path.abspath(__file__))

plt.figure()
plt.plot(range(len(epoch_loss)), epoch_loss)
plt.ylabel("Mean squared error")
plt.xlabel("Epoch")
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_11_07_mse_loss.png"), dpi=150)
plt.close()

plt.figure()
plt.plot(range(len(epoch_train_acc)), epoch_train_acc, label="Training")
plt.plot(range(len(epoch_valid_acc)), epoch_valid_acc, label="Validation")
plt.ylabel("Accuracy")
plt.xlabel("Epochs")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "fig_11_08_accuracy.png"), dpi=150)
plt.close()

print(f"Saved training curves in {out_dir}/")
