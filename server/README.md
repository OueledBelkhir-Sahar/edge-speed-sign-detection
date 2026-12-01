# API de détection de panneaux de vitesse

API REST qui détecte les panneaux de limitation de vitesse, les feux tricolores et les panneaux stop
dans des images, avec un modèle YOLO26 entraîné sur le dataset Roboflow *Self Driving Cars*.
Construite avec FastAPI.

## Fonctionnalités

- Charge le modèle entraîné (`models/best.pt`) une seule fois au démarrage
- `POST /upload` : image envoyée comme fichier (multipart), utilisable depuis la page `/docs`
- Renvoie la classe, la confiance et la boîte englobante de chaque détection, ainsi que le temps d'inférence
- Seuil de confiance réglable à chaque requête (`?conf=`)

## Prérequis

- Python 3.12 ou plus récent
- Les poids entraînés dans `models/best.pt` (à la racine du dépôt)

## Installation

Depuis la racine du dépôt :

```powershell
cd server
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Lancement

Le serveur doit être lancé **depuis le dossier `server/`**, car le chemin du modèle
(`../models/best.pt`) est relatif à ce dossier.

```powershell
uvicorn main:app --reload
```

Pour accepter les requêtes d'autres appareils du réseau (par exemple une ESP32-CAM),
ajoute `--host 0.0.0.0` et autorise le port 8000 dans le pare-feu.

Documentation interactive : <http://localhost:8000/docs>

## Endpoints

| Méthode | Route | Description |
|---|---|---|
| GET | `/health` | État du serveur et noms des classes du modèle |
| POST | `/upload` | Détecte les objets dans une image envoyée (`?conf=` facultatif) |

### Exemple : `POST /upload`

Requête (multipart, champ `file`) :

```powershell
curl.exe -X POST "http://localhost:8000/upload?conf=0.4" -F "file=@chemin\vers\image.jpg"
```

Réponse (exemple) :

```json
{
  "objects": [
    {
      "class_id": 9,
      "class_name": "Speed Limit 50",
      "confidence": 0.87,
      "bbox": [120.3, 80.1, 210.5, 170.9]
    }
  ],
  "count": 1,
  "image_size": [640, 480],
  "processing_time": 0.12
}
```

- `bbox` vaut `[x1, y1, x2, y2]` en pixels (coin haut-gauche et coin bas-droit).
- `image_size` vaut `[largeur, hauteur]`.
- `processing_time` est la durée de l'inférence, en secondes.
- `conf` est facultatif et remplace le seuil par défaut (`0.5`).

### Codes d'erreur

| Code | Signification |
|---|---|
| 400 | Fichier reçu illisible (ce n'est pas une image valide) |
| 422 | Requête invalide (fichier manquant, `conf` qui n'est pas un nombre) |

## Test du serveur

Deux façons simples de tester :

- **Depuis le navigateur** : ouvre `/docs`, déplie `POST /upload`, clique sur *Try it out*,
  choisis une image puis *Execute*.
- **Avec la webcam** : lance `client/webcam_client.py` (voir le README du dossier `client/`).

## Remarques

- La première requête est plus lente : le modèle « chauffe ». Les suivantes sont plus rapides.
- Si rien n'est détecté, essaie un seuil plus bas (`?conf=0.25`).