# Federated Learning with Personalization and Privacy for Healthcare Predictions

This repository implements a **federated learning system** for histopathology image classification using the **HMU-GC-HE-30K** dataset. The system supports multiple hospitals (virtual nodes), model comparisons, and interpretability via **Grad-CAM**.  

> ⚠️ **Note:** The dataset (~31k images) is **not included** due to size.

---

## 📂 Project Structure

├── app.py # Main script for model comparison & Grad-CAM visualization
├── train.py # Training functions for single and federated models
├── evaluate.py # Evaluation functions, metrics, and confusion matrix
├── explainability.py # Grad-CAM visualization utility
├── models.py # Contains all models: CustomCoAtNet, ResNet50, EfficientNet-B0, DenseNet121
├── requirements.txt # Python dependencies
├── data/ # Dataset folder (HMU-GC-HE-30K) [Not uploaded to Git]
└── README.md


---

## 🔧 Requirements

Install dependencies via:

```bash
pip install -r requirements.txt

Dependencies include:

torch

torchvision

numpy

pandas

scikit-learn

matplotlib

seaborn

opencv-python

⚙️ Dataset

Dataset: HMU-GC-HE-30K (Histopathology images, 8 classes: ['ADI', 'DEB', 'LYM', 'MUC', 'MUS', 'NOR', 'STR', 'TUM'])

Total images: 31,096

Partitioning: Alpha=0.5 for federated hospitals

Virtual Hospitals: 6 hospitals with different image splits

Preprocessing: Resize, random flips, normalization

| Model               | Description                                                                                |
| ------------------- | ------------------------------------------------------------------------------------------ |
| **CustomCoAtNet**   | Hybrid model: EfficientNet-B0 backbone + personalized head. Best for federated adaptation. |
| **ResNet50**        | Standard ResNet50 pretrained on ImageNet. Strong baseline.                                 |
| **EfficientNet-B0** | Lightweight pretrained model with high accuracy/FLOPs efficiency.                          |
| **DenseNet121**     | Dense connectivity backbone; good for texture-rich images.                                 |


🚀 Features

Federated Learning:

Training across multiple virtual hospitals.

Global + personalized local weights.

Evaluation Metrics:

Accuracy, F1-score, Confidence.

Confusion matrix for model analysis.

Explainability:

Grad-CAM visualization for model attention on histopathology regions.

#Usage: 

Run Model Comparison and Evaluation:

1.python app.py

Loads models (CustomCoAtNet, ResNet50, EfficientNet-B0, DenseNet121)

Evaluates them on the test set

Prints Accuracy, F1-Score, Confidence

Shows confusion matrix for selected model

Grad-CAM visualization for sample images

2.python train.py

3.evaluate trained models

#Sample Output:

✅ Total Images: 31096
✅ Classes: ['ADI', 'DEB', 'LYM', 'MUC', 'MUS', 'NOR', 'STR', 'TUM']

🏆 Federated Training Complete!

Hospital  Accuracy (%)  F1-Score  Confidence (%)
  Hosp 1     87.98        0.87      81.05
  Hosp 2     84.31        0.82      84.56
  Hosp 3     85.92        0.85      77.97
  Hosp 4     90.46        0.90      84.63
  Hosp 5     81.47        0.81      74.75
  Hosp 6     82.18        0.81      74.49

Average Accuracy: 85.39%

Average F1-Score: 0.84

Average Confidence: 79.58%

📈 Model Comparison Insight

For the HMU-GC-HE-30K histopathology dataset:

CustomCoAtNet achieved ~85–86% average accuracy and high F1-score in a federated setup.

ResNet50 and DenseNet121 are solid baselines but slightly lower (~82–84%).

EfficientNet-B0 is fast and accurate but lacks personalized adaptation.

Conclusion: CustomCoAtNet is preferred for federated histopathology analysis, combining strong global features and personalized local heads.




