# 🚗 ADAS: Système de Détection pour Véhicules Autonomes

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLO-v8-green?style=for-the-badge&logo=ultralytics&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-red?style=for-the-badge&logo=opencv&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)

> **Un système avancé de perception pour la conduite autonome, intégrant la détection d'objets en temps réel, l'estimation de distance et l'évaluation des risques de collision.**

---

## 🌟 Vue d'Ensemble

Ce projet propose une solution complète de perception pour les véhicules autonomes, basée sur l'architecture de pointe **YOLOv8**. Il ne se contente pas de détecter les objets, mais analyse la scène pour fournir des informations critiques à la prise de décision.

### 🚀 Fonctionnalités Clés

| Fonctionnalité | Description |
|----------------|-------------|
| **👁️ Détection d'Objets** | Identification précise de 5 classes : Voitures, Camions, Piétons, Cyclistes, Feux. |
| **📏 Estimation de Distance** | Calcul en temps réel de la distance des obstacles via projection géométrique. |
| **⚠️ Alerte Collision** | Système d'alerte à 3 niveaux (SAFE, WARNING, DANGER) basé sur la proximité. |
| **🎬 Analyse Vidéo** | Traitement de flux vidéo avec visualisation augmentée et statistiques. |
| **📈 Métriques Avancées** | Évaluation complète du modèle (mAP, Precision, Recall, F1-Score). |

---

## 🛠️ Architecture du Système

Le pipeline de traitement est conçu pour la performance et la fiabilité :

```mermaid
graph LR
    A[Flux Vidéo] --> B(Prétraitement)
    B --> C{Modèle YOLOv8}
    C --> D[Détection d'Objets]
    D --> E[Estimation Distance]
    E --> F[Analyse de Risque]
    F --> G[Visualisation & Alertes]
```

---

## 📂 Structure du Projet

```
ADAS-Self-Driving/
├── 📁 archive/                 # Dataset (Images & Annotations)
│   ├── labels_train.csv
│   ├── labels_val.csv
│   └── images/
├── 📓 self_driving_yolo_detection.ipynb  # Notebook Principal (Entraînement & Lab)
├── 📦 yolo_output/             # Artefacts générés
│   ├── model_package/          # Modèles exportés & Scripts d'inférence
│   └── runs/                   # Logs d'entraînement
└── 📄 README.md                # Documentation
```

---

## 💻 Installation & Démarrage Rapide

### 1. Prérequis

Assurez-vous d'avoir Python 3.8+ installé.

```bash
pip install ultralytics opencv-python matplotlib seaborn scikit-learn pandas numpy pillow tqdm
```

### 2. Téléchargement des Données

Téléchargez le [Self-Driving Cars Dataset](https://www.kaggle.com/datasets/alincijov/self-driving-cars) et extrayez-le dans le dossier `archive/`.

### 3. Lancement

Ouvrez le notebook Jupyter pour explorer le projet, entraîner le modèle et tester les fonctionnalités du Lab 1.

```bash
jupyter notebook self_driving_yolo_detection.ipynb
```

---

## 🔬 Lab 1 : Fonctionnalités ADAS Avancées

Le notebook inclut une section "Lab 1" dédiée à l'implémentation de fonctionnalités avancées d'aide à la conduite.

### Classe `VehicleDetector`

Une classe Python robuste pour l'intégration facile dans des applications réelles.

```python
from video_detector import VehicleDetector

# Initialisation
detector = VehicleDetector(model_name='yolov8n.pt')

# Détection sur une image
detections = detector.detect_vehicles(frame)

# Exemple de résultat
# [{'bbox': (100, 200, 300, 400), 'class': 'car', 'distance': 12.5, 'risk': 'SAFE'}]
```

### Niveaux d'Alerte

- 🟢 **SAFE** (> 10m) : Distance de sécurité respectée.
- 🟡 **WARNING** (5-10m) : Attention requise, véhicule proche.
- 🔴 **DANGER** (< 5m) : Risque de collision imminent !

---

## 📊 Performance & Résultats

> [!IMPORTANT]
> **Note sur l'Entraînement** : Le modèle **Nano (yolov8n)** entraîné sur **10 epochs** (configuration par défaut pour la rapidité) ne présente pas de résultats optimaux.
>
> Pour obtenir des résultats **parfaits** et une détection robuste, il est recommandé d'utiliser :
> - **Modèle** : Small (`yolov8s`) ou Medium (`yolov8m`)
> - **Epochs** : 100+

Le tableau ci-dessous illustre les performances cibles avec une configuration optimale :

| Métrique | Performance Cible |
|----------|-------------------|
| **mAP@0.5** | 0.70+ |
| **Precision** | 0.75+ |
| **Recall** | 0.70+ |
| **Vitesse** | ~30 FPS (CPU) / ~100+ FPS (GPU) |

---

## 🤝 Contribuer

Les contributions sont les bienvenues ! N'hésitez pas à ouvrir une issue ou une pull request pour :
- Ajouter de nouvelles fonctionnalités (ex: détection de lignes, lecture de panneaux).
- Optimiser les performances.
- Améliorer la documentation.

---

## 📄 Licence

Le dataset est fourni par Udacity à des fins éducatives.

---

<div align="center">
  <sub>Développé pour la communauté Open Source</sub>
</div>
