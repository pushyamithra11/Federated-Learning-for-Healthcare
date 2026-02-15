# models.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import cv2
import numpy as np

# ============================================================
# 1️⃣ Backbone / Pretrained Models
# ============================================================

def get_resnet50(num_classes):
    """Returns ResNet50 pretrained on ImageNet with custom classifier"""
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model

def get_efficientnet(num_classes):
    """Returns EfficientNet-B0 pretrained on ImageNet with custom classifier"""
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model

def get_densenet(num_classes):
    """Returns DenseNet121 pretrained on ImageNet with custom classifier"""
    model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
    model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    return model

# ============================================================
# 2️⃣ Custom CNN / Personalized CoAtNet Surrogate
# ============================================================

class PersonalizedCoAtNet(nn.Module):
    """
    Hybrid model using EfficientNet-B0 backbone + personalized classification head
    """

    def __init__(self, num_classes):
        super(PersonalizedCoAtNet, self).__init__()

        # Backbone: EfficientNet-B0
        base_model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        self.backbone = nn.Sequential(*list(base_model.children())[:-1])

        # Personalized Head (local to each client)
        self.personalized_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(1280, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        features = self.backbone(x)
        logits = self.personalized_head(features)
        return logits

# ============================================================
# 3️⃣ Grad-CAM Class
# ============================================================

class GradCAM:
    """
    Gradient-weighted Class Activation Mapping (Grad-CAM)
    """

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        # Register hooks to capture activations and gradients
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate_heatmap(self, input_image, target_class=None):
        """
        input_image: torch.Tensor, shape (1, 3, H, W)
        target_class: int or None
        """
        output = self.model(input_image)
        if target_class is None:
            target_class = torch.argmax(output)

        self.model.zero_grad()
        output[0, target_class].backward()

        # Global average pooling of gradients
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)

        # Weighted combination of activation maps
        heatmap = torch.sum(weights * self.activations, dim=1).squeeze()

        # ReLU + normalize
        heatmap = F.relu(heatmap)
        heatmap /= (torch.max(heatmap) + 1e-8)

        return heatmap.cpu().data.numpy()

# ============================================================
# 4️⃣ Optional Utility: Split global vs local weights
# ============================================================

def get_federated_weights(model, mode="global"):
    """
    Separates the model into Global weights (backbone) and Local weights (head)
    """
    state_dict = model.state_dict()
    global_weights = {}
    local_weights = {}

    for key, value in state_dict.items():
        if "backbone" in key:
            global_weights[key] = value
        else:
            local_weights[key] = value

    return global_weights if mode == "global" else local_weights
