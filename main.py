import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix
from model import MLP

np.random.seed(42)

# Load dataset
df = pd.read_csv("data/UCI_Credit_Card.csv")

# Separate features and target
X = df.drop("default.payment.next.month", axis=1).values
y = df["default.payment.next.month"].values.reshape(-1, 1)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Initialize model
model = MLP(input_size=X_train.shape[1], hidden_size=32)

epochs = 400
lr = 0.005
losses = []

# ===== TRAINING LOOP =====
for i in range(epochs):
    # Forward
    y_pred = model.forward(X_train)

    # Loss
    loss = model.compute_loss(y_train, y_pred)
    losses.append(loss)

    # Backward
    dW1, db1, dW2, db2 = model.backward(X_train, y_train)

    # Update
    model.update(dW1, db1, dW2, db2, lr)

    if i % 10 == 0:
        print(f"Epoch {i}, Loss: {loss}")

# ===== EVALUATION =====
train_pred = model.forward(X_train)
test_pred = model.forward(X_test)

train_acc = model.compute_accuracy(y_train, train_pred)
test_acc = model.compute_accuracy(y_test, test_pred)

print(f"Train Accuracy: {train_acc}")
print(f"Test Accuracy: {test_acc}")

# ===== LOSS GRAPH  =====
plt.plot(losses)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training Loss Curve")
plt.savefig("loss.png")
print("Saved loss graph to loss.png")

# ===== CONFUSION MATRIX  =====
print("Sample predictions:", test_pred[:20])
print("Min:", test_pred.min(), "Max:", test_pred.max())

threshold = 0.35
preds = (test_pred > threshold).astype(int)

cm = confusion_matrix(y_test, preds)

print("Confusion Matrix:")
print(cm)

# ===== LOG EXPERIMENT =====
with open("experiments.log", "a") as f:
    f.write("Experiment\n")
    f.write(f"Hidden Size: {16}\n")
    f.write(f"Learning Rate: {lr}\n")
    f.write(f"Epochs: {epochs}\n")
    f.write(f"Threshold: {threshold}\n")
    f.write(f"Train Accuracy: {train_acc}\n")
    f.write(f"Test Accuracy: {test_acc}\n")
    f.write(f"Confusion Matrix:\n{cm}\n")
    f.write("\n----------------------\n\n")