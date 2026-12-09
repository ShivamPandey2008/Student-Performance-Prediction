
import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
from model import WideAndDeep

from torch.utils.data import DataLoader
from dataSet import WideAndDeepDataset

from dataSet import WideAndDeepDataset

# Import preprocessed training, validation and testing data
from data_preprocessing import (
    X_wide_train, X_deep_train, y_train_tensor,
    X_wide_val, X_deep_val, y_val_tensor,
    X_wide_test, X_deep_test, y_test_tensor
)

train_dataset = WideAndDeepDataset(
    X_wide_train, X_deep_train, y_train_tensor
)

val_dataset = WideAndDeepDataset(
    X_wide_val, X_deep_val, y_val_tensor
)

test_dataset = WideAndDeepDataset(
    X_wide_test, X_deep_test, y_test_tensor
)

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False
)


n_features = X_wide_train.shape[1]

model = WideAndDeep(n_features)

criterion = nn.MSELoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)


# Function to train the model for one epoch
def train_one_epoch(model, train_loader, criterion, optimizer):
    model.train()
    total_loss = 0.0

    for input_dict, y_batch in train_loader:
        X_wide = input_dict["X_wide"]
        X_deep = input_dict["X_deep"]

        optimizer.zero_grad()

        predictions = model(X_wide, X_deep)
        loss = criterion(predictions, y_batch)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(y_batch)

    average_loss = total_loss / len(train_loader.dataset)

    return average_loss

# Function to evaluate the model on validation data
def validate_one_epoch(model, val_loader, criterion):
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for input_dict, y_batch in val_loader:
            X_wide = input_dict["X_wide"]
            X_deep = input_dict["X_deep"]

            predictions = model(X_wide, X_deep)
            loss = criterion(predictions, y_batch)

            total_loss += loss.item() * len(y_batch)

    average_loss = total_loss / len(val_loader.dataset)

    return average_loss


epochs = 100

for epoch in range(epochs):
    train_loss = train_one_epoch(
        model, train_loader, criterion, optimizer
    )

    val_loss = validate_one_epoch(
        model, val_loader, criterion
    )

    print(
        f"Epoch {epoch + 1}/{epochs} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f}"
    )

# Function to evaluate the final model on test data
def test_model(model, test_loader, criterion):
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for inputs, targets in test_loader:
            X_wide = inputs["X_wide"]
            X_deep = inputs["X_deep"]

            predictions = model(X_wide, X_deep)
            loss = criterion(predictions, targets)

            total_loss += loss.item() * targets.size(0)

    test_loss = total_loss / len(test_loader.dataset)

    return test_loss


test_loss = test_model(
    model, test_loader, criterion
)

print(f"Test MSE: {test_loss:.4f}")
print(f"Test RMSE: {test_loss ** 0.5:.4f}")

torch.save(model.state_dict(), "wide_and_deep.pth")
print("Model saved successfully.")

