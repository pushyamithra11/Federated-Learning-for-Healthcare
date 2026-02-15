# evaluate.py

import torch
import torch.nn.functional as F
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# 1️⃣ Evaluate Multiple Models on a Dataset
# ============================================================

def evaluate_models(models_dict, data_loaders, device=None):
    """
    Evaluates multiple models and returns a DataFrame with metrics.

    Args:
        models_dict: dict of models, e.g. {"Custom": model1, "ResNet50": model2}
        data_loaders: dict of DataLoaders, same keys as models_dict
        device: torch.device

    Returns:
        pandas.DataFrame with Accuracy, F1-score, Confidence
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    results = []

    for name, model in models_dict.items():
        loader = data_loaders[name]
        model.to(device)
        model.eval()

        y_true = []
        y_pred = []
        confidences = []

        with torch.no_grad():
            for images, labels in loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)

                probs = F.softmax(outputs, dim=1)
                max_probs, preds = torch.max(probs, dim=1)

                y_true.extend(labels.cpu().numpy())
                y_pred.extend(preds.cpu().numpy())
                confidences.extend(max_probs.cpu().numpy())

        acc = accuracy_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred, average='weighted')
        avg_conf = sum(confidences) / len(confidences)

        results.append({
            "Model": name,
            "Accuracy (%)": acc*100,
            "F1-Score": f1,
            "Confidence (%)": avg_conf*100
        })

    df_results = pd.DataFrame(results)
    return df_results

# ============================================================
# 2️⃣ Global Confusion Matrix (All Models)
# ============================================================

def plot_confusion_matrix(model, data_loader, class_names, device=None, title="Confusion Matrix"):
    """
    Plots the confusion matrix for a single model
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.to(device)
    model.eval()

    y_true = []
    y_pred = []

    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, dim=1)

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='mako', xticklabels=class_names, yticklabels=class_names)
    plt.title(title)
    plt.ylabel('Ground Truth')
    plt.xlabel('Predicted Label')
    plt.show()

# ============================================================
# 3️⃣ Example Usage
# ============================================================

if __name__ == "__main__":
    from torchvision import datasets, transforms
    from torch.utils.data import DataLoader
    from models import PersonalizedCoAtNet, get_resnet50, get_efficientnet, get_densenet

    # ------------------------
    # Data pipeline
    # ------------------------
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    test_dataset = datasets.ImageFolder(root="data/test", transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

    class_names = test_dataset.classes

    # ------------------------
    # Load trained models
    # ------------------------
    num_classes = len(class_names)

    # Replace these with your saved weights if needed
    models_dict = {
        "Custom": PersonalizedCoAtNet(num_classes=num_classes),
        "ResNet50": get_resnet50(num_classes),
        "EfficientNet-B0": get_efficientnet(num_classes),
        "DenseNet121": get_densenet(num_classes)
    }

    data_loaders = {name: test_loader for name in models_dict.keys()}

    # Optionally load saved weights
    # models_dict["Custom"].load_state_dict(torch.load("checkpoints/custom.pth"))

 
    df_results = evaluate_models(models_dict, data_loaders)
    print("\n" + "="*50)
    print(df_results.to_string(index=False))
    print("="*50)

   
    plot_confusion_matrix(models_dict["Custom"], test_loader, class_names, title="Custom Model Confusion Matrix")
