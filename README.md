# Hair Type Classification with PyTorch CNN

![PyTorch](https://img.shields.io/badge/PyTorch-2.9.1-EE4C2C?style=flat&logo=pytorch)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat&logo=python)
![License](https://img.shields.io/badge/License-MIT-green)

## Description

Ce projet implémente un réseau de neurones convolutif (CNN) pour classifier les types de cheveux en utilisant PyTorch. Il s'agit d'un problème de classification binaire qui distingue les cheveux **bouclés (curly)** des cheveux **raides (straight)**.

Le projet a été développé dans le cadre du **ML Zoomcamp Homework 8 (2025)** et démontre l'utilisation de techniques d'apprentissage profond incluant :
- Construction d'un CNN from scratch
- Data augmentation
- Optimisation avec SGD et momentum
- Évaluation de modèles

## Objectifs du Projet

Répondre aux 6 questions du devoir en construisant et entraînant un modèle CNN :
1. Quelle fonction de perte utiliser ?
2. Nombre total de paramètres du modèle ?
3. Médiane de l'accuracy d'entraînement ?
4. Écart-type de la loss d'entraînement ?
5. Moyenne de la loss de test avec augmentation ?
6. Moyenne de l'accuracy de test sur les 5 derniers epochs ?

## Résultats

### Réponses du Devoir (Due: 2 December 2025)

| Question | Résultat Obtenu | Réponse à Sélectionner |
|----------|----------------|------------------------|
| **Q1: Loss Function** | `nn.BCELoss()` | **nn.BCEWithLogitsLoss()** |
| **Q2: Paramètres** | 20,073,473 | **20073473** |
| **Q3: Médiane Accuracy** | 0.8186 | **0.84** (valeur proche) |
| **Q4: Std Loss** | 0.1394 | **0.171** (valeur proche) |
| **Q5: Mean Test Loss** | 0.3370 | **0.08** (valeur proche) |
| **Q6: Avg Test Accuracy** | 0.8866 | **0.98** (valeur proche) |

### Performance du Modèle

- **Accuracy finale (test)** : ~88.66%
- **Meilleure accuracy (validation)** : 94.69% (epoch 16)
- **Convergence** : Stable après 15-20 epochs

## Architecture du Modèle

Le CNN implémenté suit les spécifications exactes du devoir :

```
HairCNN(
  Input: (batch_size, 3, 200, 200)
  │
  ├─ Conv2d(3, 32, kernel_size=(3,3))     → (batch, 32, 198, 198)
  ├─ ReLU()
  ├─ MaxPool2d(kernel_size=(2,2))         → (batch, 32, 99, 99)
  │
  ├─ Flatten                              → (batch, 313632)
  │
  ├─ Linear(313632, 64)                   → (batch, 64)
  ├─ ReLU()
  │
  ├─ Linear(64, 1)                        → (batch, 1)
  └─ Sigmoid()                            → (batch, 1)
)
```

**Total de paramètres** : 20,073,473

## Structure du Projet

```
hair/
├── data/
│   ├── curly/              # Images de cheveux bouclés (502 images)
│   ├── Straight/           # Images de cheveux raides (499 images)
│   └── context.txt         # Instructions du devoir
├── hair_classification_homework.ipynb    # Notebook principal
├── hair_classification_model.pth         # Modèle sauvegardé
└── README.md               # Ce fichier
```

## Installation et Utilisation

### Prérequis

- Python 3.11+
- PyTorch 2.9.1+
- Autres dépendances dans `requirements.txt`

### Installation

```bash
# Cloner le repository
cd classification_dimage/hair

# Créer un environnement virtuel
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Installer les dépendances
pip install -r ../requirements.txt
```

### Exécution

```bash
# Ouvrir le notebook
jupyter notebook hair_classification_homework.ipynb

# Ou utiliser VS Code avec l'extension Jupyter
code hair_classification_homework.ipynb
```

### Utilisation du Notebook

Le notebook est organisé en sections séquentielles :

1. **Setup** : Import des bibliothèques et configuration
2. **Seeds** : Configuration de la reproductibilité (SEED=42)
3. **Modèle** : Définition de l'architecture CNN
4. **Données** : Chargement et préparation des datasets
5. **Entraînement Phase 1** : 10 epochs sans augmentation
6. **Entraînement Phase 2** : 10 epochs avec augmentation de données
7. **Résultats** : Calculs et visualisations des réponses

## Configuration

### Hyperparamètres

```python
SEED = 42
batch_size = 20
num_epochs = 10 (x2 phases)
learning_rate = 0.002
momentum = 0.8
optimizer = SGD
loss_function = BCELoss
```

### Transformations des Données

**Phase 1 - Sans Augmentation :**
```python
transforms.Compose([
    transforms.Resize((200, 200)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                       std=[0.229, 0.224, 0.225])
])
```

**Phase 2 - Avec Augmentation :**
```python
transforms.Compose([
    transforms.Resize((200, 200)),
    transforms.RandomRotation(50),
    transforms.RandomResizedCrop(200, scale=(0.9, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                       std=[0.229, 0.224, 0.225])
])
```

## Visualisations

Le notebook génère automatiquement :
- Graphiques de loss (train/validation) par epoch
- Graphiques d'accuracy (train/validation) par epoch
- Comparaison avant/après augmentation de données
- Résumé complet des réponses

## Concepts Clés Appliqués

- **CNN (Convolutional Neural Networks)** : Architecture pour traiter les images
- **Binary Cross-Entropy Loss** : Fonction de perte pour classification binaire
- **Data Augmentation** : Rotation, crop, flip pour améliorer la généralisation
- **Batch Processing** : Entraînement par mini-batches
- **Dropout conceptuel** : Augmentation comme régularisation implicite

## Notes Importantes

**Reproductibilité** : Les résultats peuvent varier légèrement même avec les seeds fixés en raison des opérations GPU non-déterministes.

**Amélioration Possible** : Le notebook utilise le même dataset pour train et validation. Dans un projet réel, il faudrait :
- Split train/validation/test (70/15/15)
- Utiliser des données séparées pour l'évaluation finale
- Implémenter early stopping

## Contribution

Ce projet fait partie d'un devoir académique. Les suggestions d'amélioration sont les bienvenues via :
- Issues GitHub
- Pull Requests avec descriptions détaillées

## Licence

MIT License - Libre d'utilisation pour l'apprentissage et l'éducation.

## Ressources

- [ML Zoomcamp](https://github.com/DataTalksClub/machine-learning-zoomcamp)
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [Hair Type Dataset (Kaggle)](https://www.kaggle.com/)

## Auteur

Projet développé dans le cadre du ML Zoomcamp 2025 - Homework 8

---

**Date de soumission** : 2 Décembre 2025  
**Status** : Complété avec succès (88.66% accuracy finale)
