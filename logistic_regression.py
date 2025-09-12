import os
from PIL import Image
import numpy as np
import math 
import pandas as pd

def load_test_images(path):
    X, filenames = [], []
    for file in sorted(os.listdir(path)):  # sorted keeps order consistent
        img_path = os.path.join(path, file)
        img = Image.open(img_path).convert('L')  # convert to grayscale
        img = img.resize((28, 28))               # resize if needed
        X.append(np.array(img).flatten())        # flatten to 784
        filenames.append(file)
    return np.array(X), filenames

def load_mnist_from_folder(path):
    X, y = [], []
    for label in range(10):   # digits 0–9
        folder = os.path.join(path, str(label))
        for file in os.listdir(folder):
            img_path = os.path.join(folder, file)
            img = Image.open(img_path).convert('L')  # grayscale
            img = img.resize((28,28))               # ensure 28x28
            X.append(np.array(img).flatten())       # flatten to 784
            y.append(label)
    return np.array(X), np.array(y)

def softmax(z):
    # z shape: (m, n_classes)
    z = z - np.max(z, axis=1, keepdims=True)  # for numerical stability
    exp_z = np.exp(z)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    return nz

def forward_pass(X, W, b):
    return softmax(X@W + b)

def loss_function(z, y_train):
    m = y_train.shape[0]
    summ = 0
    for i in range(0,m):
        y_hat = z[i, y_train[i]]        #basically z is the softmax probability of the whole batch, so z = m x 10
        summ += math.log(y_hat)

    L = -summ/m
    return L

def backward_pass(X, y_train, z):
    m = X.shape[0]
    
    # error term
    error = z.copy()
    error[np.arange(m), y_train] -= 1
    
    # gradients
    grad_W = X.T @ error / m
    grad_b = np.mean(error, axis=0, keepdims=True)
    
    return grad_W, grad_b

def update_parameters(W, b, grad_W, grad_b, lr=0.1):
    W -= lr * grad_W
    b -= lr * grad_b
    return W, b

def train(X_train, y_train, lr=0.1, epochs=10, batch_size=64):
    n_features = X_train.shape[1]
    n_classes = 10

    # initialize parameters
    W = 0.01 * np.random.randn(n_features, n_classes)
    b = np.zeros((1, n_classes))

    for epoch in range(epochs):
        # shuffle the training data
        indices = np.arange(X_train.shape[0])
        np.random.shuffle(indices)
        X_train, y_train = X_train[indices], y_train[indices]

        # mini-batch training
        for i in range(0, X_train.shape[0], batch_size):
            X_batch = X_train[i:i+batch_size]
            y_batch = y_train[i:i+batch_size]

            # forward pass
            z = forward_pass(X_batch, W, b)

            # loss (optional, for monitoring)
            loss = loss_function(z, y_batch)

            # backward pass
            grad_W, grad_b = backward_pass(X_batch, y_batch, z)

            # update parameters
            W, b = update_parameters(W, b, grad_W, grad_b, lr)

        print(f"Epoch {epoch+1}, Loss: {loss:.4f}")

    return W, b

def predict(X, W, b):
    z = forward_pass(X, W, b)
    return np.argmax(z, axis=1)

def main():
    # Hyperparameters
    lr = 0.1
    epochs = 10
    batch_size = 64

    global W, b  # use the weights you already initialized

    # ---- Step 1: Train the model ----
    W, b = train(X_train, y_train, lr=lr, epochs=epochs, batch_size=batch_size)

    # ---- Step 2: Predict on test set ----
    y_test_pred = predict(X_test, W, b)

    # ---- Step 3: Save or display predictions ----
    submission = pd.DataFrame({'FileName': test_files, 'Label': y_test_pred})
    submission.to_csv('mnist_predictions.csv', index=False)
    print("Predictions saved to mnist_predictions.csv")

# Run the main function

# data preparation
X_train, y_train = load_mnist_from_folder("/Users/tanisha/Downloads/archive-2/trainingSet/trainingSet")
X_test, test_files = load_test_images("/Users/tanisha/Downloads/archive-2/testSet/testSet")

X_train = X_train/255.0
X_test = X_test/255.0

# initialise
np.random.seed(42)          #this is for reproducibility - same number sequence will be generated each time. (42 is just a popular choice).
#basically any integer would mean the random sequence starts from that number. because random sequences are not random!! 
W = 0.01 * np.random.randn(784, 10)
b = np.zeros((1,10))
if __name__ == "__main__":
    main()

