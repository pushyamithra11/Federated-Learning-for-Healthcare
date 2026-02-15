# app.py
import torch
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

# Import all modular components
from models import PersonalizedCoAtNet, get_resnet50, get_efficientnet, get_densenet, GradCAM
from train import train_model
from evaluate import evaluate_models, plot_confusion_matrix

import matplotlib.pyplot as plt

# ============================================================
# 1️⃣ Device Setup
# ============================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ============================================================
# 2️⃣ Dataset / DataLoader
# ============================================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# Replace with your actual paths
train_dataset = datasets.ImageFolder(root="data/train", transform=transform)
val_dataset   = datasets.ImageFolder(root="data/val", transform=transform)
test_dataset  = datasets.ImageFolder(root="data/test", transform=transform)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=16, shuffle=False)
test_loader  = DataLoader(test_dataset, batch_size=16, shuffle=False)

class_names = train_dataset.classes
num_classes = len(class_names)

# ============================================================
# 3️⃣ Model Setup
# ============================================================

# Dictionary for comparing multiple models
models_dict = {
    "CustomCoAtNet": PersonalizedCoAtNet(num_classes=num_classes),
    "ResNet50": get_resnet50(num_classes),
    "EfficientNet-B0": get_efficientnet(num_classes),
    "DenseNet121": get_densenet(num_classes)
}

# Move all models to device
for m in models_dict.values():
    m.to(device)

# ============================================================
# 4️⃣ Training / Load pretrained weights
# ============================================================

# If weights are already trained in Colab, load them instead of retraining
# Example:
# models_dict["CustomCoAtNet"].load_state_dict(torch.load("checkpoints/custom.pth"))

# Or train here if needed
# for name, model in models_dict.items():
#     print(f"Training {name}...")
#     train_model(model, train_loader, val_loader, epochs=5, device=device)

# ============================================================
# 5️⃣ Evaluation
# ============================================================

# Evaluate all models on test set
data_loaders = {name: test_loader for name in models_dict.keys()}
df_results = evaluate_models(models_dict, data_loaders, device=device)

print("\n" + "="*50)
print(df_results.to_string(index=False))
print("="*50)

# Plot confusion matrix for the Custom model
plot_confusion_matrix(models_dict["CustomCoAtNet"], test_loader, class_names, device=device,
                      title="CustomCoAtNet Confusion Matrix")

# ============================================================
# 6️⃣ Grad-CAM Visualization
# ============================================================

def visualize_sample_gradcam(model, dataset, index=0):
    model.eval()
    img_tensor, label = dataset[index]
    input_batch = img_tensor.unsqueeze(0).to(device)

    # Select the last convolutional layer
    backbone_layers = list(model.backbone.children())
    if isinstance(backbone_layers[-1], torch.nn.AdaptiveAvgPool2d):
        target_layer = backbone_layers[-2]
    else:
        target_layer = backbone_layers[-1]

    cam = GradCAM(model, target_layer)
    mask = cam.generate_heatmap(input_batch)

    img_show = img_tensor.permute(1, 2, 0).cpu().numpy()
    img_show = (img_show * 0.229) + 0.485
    img_show = np.clip(img_show, 0, 1)

    heatmap = cv2.resize(mask, (img_show.shape[1], img_show.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap_img = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap_img = cv2.cvtColor(heatmap_img, cv2.COLOR_BGR2RGB)
    superimposed_img = heatmap_img * 0.4 + (img_show * 255) * 0.6
    superimposed_img = np.clip(superimposed_img, 0, 255).astype(np.uint8)

    # Plot
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.imshow(img_show)
    plt.title(f"Original: {class_names[label]}")
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.imshow(superimposed_img)
    plt.title("Grad-CAM: Pathological Attention")
    plt.axis('off')
    plt.show()

# Example visualization
visualize_sample_gradcam(models_dict["CustomCoAtNet"], test_dataset, index=5)
