# edge-speed-sign-detection

Détection de **panneaux de limitation de vitesse, feux tricolores et panneaux stop** avec **YOLO26n**, servie par une API FastAPI et testée en direct avec une webcam. Un pré-filtre léger côté client (« edge ») décide quand envoyer une image au modèle, pour limiter les calculs.

## Sommaire

- [Aperçu](#aperçu)
- [Structure du dépôt](#structure-du-dépôt)
- [Prérequis](#prérequis)
- [Dataset](#dataset)
- [Entraînement](#entraînement)
- [Résultats](#résultats)
- [Utilisation du modèle](#utilisation-du-modèle)
- [Serveur d'inférence (API)](#serveur-dinférence-api)
- [Client webcam](#client-webcam)
- [Limites connues](#limites-connues)
- [Pistes d'amélioration](#pistes-damélioration)
- [État du projet](#état-du-projet)
- [Crédits et licence](#crédits-et-licence)

## Aperçu

Le projet est terminé et comporte trois briques :

1. **Entraînement** : un modèle léger YOLO26n détecte 15 classes (feu vert, feu rouge, panneaux de vitesse de 10 à 120 km/h, stop).
2. **Serveur d'inférence** : une API FastAPI charge `models/best.pt` et renvoie, pour chaque image reçue, les objets détectés (classe, confiance, boîte) et le temps de calcul.
3. **Client webcam** : un script OpenCV filtre d'abord les images sur la couleur rouge (forme ronde) et n'envoie au serveur que les images qui contiennent un candidat. On évite ainsi d'interroger le modèle à chaque image, ce qui limite la charge du serveur et le trafic réseau.

```mermaid
flowchart LR
    A[Webcam] --> B["Filtre rouge + forme ronde<br/>(client/trigger.py)"]
    B -- candidat trouvé --> C["Envoi JPEG<br/>(client/webcam_client.py)"]
    C -- POST /upload --> D["API FastAPI<br/>(server/main.py)"]
    D --> E["YOLO26n<br/>(models/best.pt)"]
    E --> D
    D -- JSON : classe, confiance, bbox --> C
    C --> F[Affichage des boîtes]
```

## Structure du dépôt

```
edge-speed-sign-detection/
├── training/
│   ├── base/
│   │   └── yolo26n.pt        # Modèle de départ (poids pré-entraînés)
│   ├── dataset/
│   │   ├── data.yaml         # Configuration du dataset (15 classes)
│   │   └── test/images/      # 6 images d'exemple pour tester le modèle
│   ├── runs/                 # Courbes et matrices de confusion de l'entraînement
│   └── train.py              # Script d'entraînement
├── models/
│   └── best.pt               # Modèle final entraîné
├── server/
│   ├── main.py               # API FastAPI (/, /health, /upload)
│   ├── requirements.txt
│   └── README.md             # Documentation détaillée de l'API
├── client/
│   ├── webcam_client.py      # Client webcam : capture, envoi, affichage
│   ├── trigger.py            # Pré-filtre : détection de formes rouges rondes
│   └── requirements.txt
├── .gitignore
└── README.md
```

## Prérequis

- Python 3.10 ou plus récent pour l'entraînement ; Python 3.12 ou plus récent pour le serveur (testé avec 3.14)
- GPU NVIDIA avec CUDA pour l'entraînement (testé sur une RTX 2050, 4 Go)
- Une webcam pour le client (le script utilise le backend DirectShow de Windows, voir [Client webcam](#client-webcam))
- Chaque partie a ses propres dépendances :

| Partie | Installation |
|---|---|
| Entraînement | `pip install ultralytics` |
| Serveur | `pip install -r server/requirements.txt` |
| Client | `pip install -r client/requirements.txt` |

## Dataset

- **Source** : [Self-Driving Cars, Roboflow Universe](https://universe.roboflow.com/selfdriving-car-qtywx/self-driving-cars-lfjou/dataset/6) (version 6)
- **Licence** : CC BY 4.0 (attribution : auteurs du dataset sur Roboflow Universe)
- **Format** : YOLO (images, labels, `data.yaml`)
- **Classes (15)** : `Green Light`, `Red Light`, `Speed Limit 10`, `20`, `30`, `40`, `50`, `60`, `70`, `80`, `90`, `100`, `110`, `120`, `Stop`
- **Découpage** : train / valid / test

Les images d'entraînement et de validation ne sont **pas versionnées** (volume trop important pour Git). Le dépôt contient seulement `training/dataset/data.yaml` et quelques images d'exemple dans `training/dataset/test/images/`.

### Reproduire le dataset

1. Ouvrir le lien Roboflow ci-dessus.
2. Exporter la version 6 du dataset au format **YOLO**.
3. Extraire l'archive dans `training/dataset/` de façon à obtenir :

```
training/dataset/
├── data.yaml
├── train/  (images/, labels/)
├── valid/  (images/, labels/)
└── test/   (images/, labels/)
```

### Répartition des classes

Le dataset est **déséquilibré** : environ 540 à 585 exemples pour chaque feu, 170 à 335 pour la plupart des limitations de vitesse, mais seulement 101 pour `Speed Limit 110` et **19 pour `Speed Limit 10`**. Les objets sont aussi surtout centrés dans l'image, avec beaucoup de petites boîtes. Ces points expliquent en partie les faiblesses décrites dans [Limites connues](#limites-connues).

## Entraînement

Depuis la racine du dépôt :

```bash
python training/train.py
```

Ou directement en ligne de commande :

```bash
yolo detect train data=training/dataset/data.yaml model=training/base/yolo26n.pt epochs=50 imgsz=640 batch=8 device=0 workers=2 patience=15 fliplr=0.0
```

Une nouvelle exécution écrit ses résultats dans `training/runs/detect/train/`.

### Hyperparamètres

| Paramètre | Valeur | Remarque |
|---|---|---|
| Modèle de départ | `yolo26n.pt` | Poids pré-entraînés |
| `epochs` | 50 | |
| `imgsz` | 640 | |
| `batch` | 8 | Limité par la mémoire GPU (4 Go) |
| `patience` | 15 | Arrêt anticipé sans amélioration |
| `fliplr` | 0.0 | Pas de flip horizontal : les chiffres seraient inversés |
| `workers` | 2 | |

## Résultats

Les courbes de l'entraînement final sont dans `training/runs/`.

| Métrique | Valeur |
|---|---|
| Précision | ≈ 0,95 |
| Rappel | ≈ 0,95 |
| mAP@50 | 0,972 |
| mAP@50-95 | ≈ 0,83 |
| F1 maximal (toutes classes) | 0,96 pour un seuil de confiance de 0,434 |

> Les valeurs marquées ≈ sont lues sur les courbes de `results.png`. Les valeurs exactes se trouvent dans la dernière ligne de `results.csv`.

![Courbes d'entraînement](training/runs/results.png)

### Lecture des courbes

- **Pas de surapprentissage** : les pertes d'entraînement (`box`, `cls`, `l1`) et de validation baissent ensemble et se stabilisent vers l'epoch 30-40. La loss de validation ne remonte pas.
- **Seuil de confiance** : le meilleur compromis précision/rappel est obtenu vers **0,43** (F1 = 0,96). À partir de 0,93, toutes les détections sont correctes (précision = 1,00).
- **Résultats par classe** (AP@50, courbe précision-rappel) : la plupart des classes sont entre 0,98 et 0,995 (`Stop` : 0,995). Les deux plus faibles sont `Green Light` (0,900) et `Red Light` (0,830).

| Courbe F1 | Courbe précision-rappel |
|---|---|
| ![F1](training/runs/BoxF1_curve.png) | ![PR](training/runs/BoxPR_curve.png) |

| Courbe de précision | Courbe de rappel |
|---|---|
| ![Précision](training/runs/BoxP_curve.png) | ![Rappel](training/runs/BoxR_curve.png) |

### Matrices de confusion

| Matrice brute | Matrice normalisée |
|---|---|
| ![Matrice de confusion](training/runs/confusion_matrix.png) | ![Matrice normalisée](training/runs/confusion_matrix_normalized.png) |

Principales confusions visibles : feu vert / feu rouge, `Speed Limit 20` prédit comme `30`, `Speed Limit 100` / `110`, et `Speed Limit 90` (la plus faible des limitations). La colonne « background » de la matrice brute est très grande : elle regroupe des détections de faible confiance et ne reflète pas la précision obtenue au seuil recommandé.

## Utilisation du modèle

```python
from ultralytics import YOLO

model = YOLO("models/best.pt")
results = model("training/dataset/test/images/stop.jpg", conf=0.43)
results[0].show()
```

## Serveur d'inférence (API)

Une API FastAPI expose le modèle `models/best.pt` : un client envoie une image, le serveur renvoie les objets détectés (classe, confiance, boîte) et le temps de calcul. Le modèle est chargé une seule fois au démarrage.

Lancement rapide (depuis la racine du dépôt) :

```powershell
cd server
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload
```

> Le serveur doit être lancé **depuis le dossier `server/`** : le chemin du modèle (`../models/best.pt`) est relatif à ce dossier.

Documentation interactive : <http://localhost:8000/docs>

| Méthode | Route | Rôle |
|---|---|---|
| GET | `/` | Message de bienvenue |
| GET | `/health` | État du serveur, classes du modèle et seuil de confiance par défaut |
| POST | `/upload` | Détection sur une image envoyée comme fichier (`?conf=` facultatif) |

Exemple :

```powershell
curl.exe -X POST "http://localhost:8000/upload?conf=0.4" -F "file=@training\dataset\test\images\stop.jpg"
```

Le seuil par défaut du serveur est de **0,5** ; il peut être remplacé à chaque requête avec `?conf=`. Documentation complète, format de la réponse et codes d'erreur : [`server/README.md`](server/README.md).

## Client webcam

Le client capture la webcam, repère les formes rouges rondes, et envoie l'image au serveur seulement quand il y en a une.

1. Lancer le serveur (voir ci-dessus).
2. Dans un autre terminal :

```powershell
cd client
pip install -r requirements.txt
python webcam_client.py
```

**Fonctionnement :**

- `trigger.py` convertit l'image en HSV, isole le rouge (deux plages de teinte), nettoie le masque, puis garde les contours assez grands (`min_area=400`) et assez ronds (`min_circularity=0.6`).
- Les candidats sont encadrés en **jaune** ; les détections renvoyées par le modèle sont encadrées en **vert** et restent affichées 2 secondes.
- L'envoi se fait dans un thread séparé (la vidéo ne se fige pas), avec au moins 1 seconde entre deux envois.
- Touches : `q` quitte, `s` force un envoi. Une fenêtre `mask` montre ce que voit le filtre rouge.

**Remarques :**

- L'adresse du serveur est définie par la constante `URL` en haut de `webcam_client.py` (`http://localhost:8000/upload` par défaut). Pour joindre un serveur sur une autre machine, change cette valeur et lance le serveur avec `--host 0.0.0.0`.
- Le script ouvre la webcam avec `cv2.CAP_DSHOW` (Windows). Sous Linux ou macOS, remplace par `cv2.VideoCapture(0)`.

## Limites connues

- **Feux tricolores** : ce sont les classes les moins bien détectées (AP@50 de 0,90 et 0,83) et elles se confondent entre elles. Les feux sont souvent petits dans l'image.
- **Panneaux proches** : confusions entre `20`/`30` et `100`/`110`, et `90` plus faible que les autres.
- **`Speed Limit 10`** : seulement 19 exemples d'entraînement, la classe n'apparaît pas dans les courbes de validation. Ses résultats ne sont pas fiables.
- **Pré-filtre du client** : il ne réagit qu'au **rouge**. Un feu vert seul ne déclenche donc pas d'envoi.
- **Biais de position** : les objets du dataset sont presque tous au centre de l'image.

## Pistes d'amélioration

Ces pistes ne sont pas prévues dans le cadre de ce projet :

- Améliorer la détection des feux et de `Speed Limit 10` : ajouter des images et rééquilibrer les classes.
- Élargir le pré-filtre du client pour qu'il réagisse aussi aux feux verts.
- Exporter le modèle vers un format plus léger (ONNX, TFLite) pour un éventuel déploiement embarqué.

## État du projet

Projet terminé : entraînement du modèle, serveur d'inférence FastAPI et client webcam sont fonctionnels. Le déploiement embarqué (ESP32-CAM, Edge Impulse) n'a pas été réalisé.

## Crédits et licence

- Dataset : *Self-Driving Cars* sur [Roboflow Universe](https://universe.roboflow.com/selfdriving-car-qtywx/self-driving-cars-lfjou), licence CC BY 4.0.
- Modèle : [Ultralytics YOLO](https://github.com/ultralytics/ultralytics).