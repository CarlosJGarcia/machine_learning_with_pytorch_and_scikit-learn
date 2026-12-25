from sklearn.datasets import fetch_openml                       # Imports scikit-learn's loader for OpenML datasets

# ML convention: uppercase = 2D, lowercase = 1D
X, y = fetch_openml('mnist_784', version=1, return_X_y=True)    # Downloads MNIST 70,000 28×28 b/w images (28x28 = 784 pixels/image)
X = X.values                                                    # NumPy 2D array (70000, 784) with the images
y = y.astype(int).values                                        # NumPy 1D vector (70000, ) with the labels