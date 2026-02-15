# train.py

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

# models.py should contain all models including PersonalizedCoAtNet, ResNet50, etc.
from models import PersonalizedCoAtNet, get_resnet50, get_efficientnet, get_densenet

# ============================================================
# 1️⃣ Training Function for a Single Model
# ============================================================

def train_model(model, train_loader, val_loader=None, epochs=5, lr=1e-4, device=None):
    """
    Trains a PyTorch model on the given train_loader.

    Args:
        model       : PyTorch model
        train_loader: DataLoader for training
        val_loader  : Optional DataLoader for validation
        epochs      : Number of epochs
        lr          : Learning rate
        device      : torch.device, optional

    Returns:
        model       : Trained model
        history     : Dict containing loss and optional val accuracy
    """

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)

    history = {"train_loss": [], "val_acc": []}

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}", leave=False):
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)

        epoch_loss = running_loss / len(train_loader.dataset)
        history["train_loss"].append(epoch_loss)

        # Validation
        if val_loader:
            model.eval()
            correct = 0
            total = 0
            with torch.no_grad():
                for images, labels in val_loader:
                    images, labels = images.to(device), labels.to(device)
                    outputs = model(images)
                    _, preds = torch.max(outputs, 1)
                    total += labels.size(0)
                    correct += (preds == labels).sum().item()
            val_acc = correct / total
            history["val_acc"].append(val_acc)
            print(f"Epoch [{epoch+1}/{epochs}] - Loss: {epoch_loss:.4f} - Val Acc: {val_acc*100:.2f}%")
        else:
            print(f"Epoch [{epoch+1}/{epochs}] - Loss: {epoch_loss:.4f}")

    return model, history

# ============================================================
# 2️⃣ Example Usage
# ============================================================

if __name__ == "__main__":
    from torchvision import datasets, transforms
    from torch.utils.data import DataLoader

    # ------------------------
    # Data pipeline (example)
    # ------------------------
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # Replace this with your local path or use Colab mounted drive
    train_dataset = datasets.ImageFolder(root="data/train", transform=transform)
    val_dataset   = datasets.ImageFolder(root="data/val", transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader   = DataLoader(val_dataset, batch_size=16, shuffle=False)

    # ------------------------
    # Model selection
    # ------------------------
    num_classes = len(train_dataset.classes)

    model = PersonalizedCoAtNet(num_classes=num_classes)
    # Alternatively:
    # model = get_resnet50(num_classes)
    # model = get_efficientnet(num_classes)
    # model = get_densenet(num_classes)

    # ------------------------
    # Training
    # ------------------------
    trained_model, history = train_model(model, train_loader, val_loader, epochs=5)
