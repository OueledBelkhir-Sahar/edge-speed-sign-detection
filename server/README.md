# API de détection de panneaux de vitesse

API REST qui détecte les panneaux de limitation de vitesse, les feux tricolores et les panneaux stop
dans des images, avec un modèle YOLO26 entraîné sur le dataset Roboflow *Self Driving Cars*.
Construite avec FastAPI.

## Fonctionnalités

- Charge le modèle entraîné (`models/best.pt`) une seule fois au démarrage
- `POST /detect` : image envoyée en base64 dans un corps JSON
- `POST /upload` : image envoyée comme fichier (pratique depuis la page `/docs`)
- Renvoie la classe, la confiance et la boîte englobante de chaque détection, ainsi que le temps d'inférence
- Codes d'erreur explicites pour les images invalides ou trop volumineuses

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
copy .env.example .env
```

## Configuration

Les réglages sont lus dans le fichier `.env` (tous facultatifs) :

| Variable | Valeur par défaut | Description |
|---|---|---|
| `MODEL_PATH` | `../models/best.pt` | Chemin des poids YOLO |
| `CONF_THRESHOLD` | `0.5` | Confiance minimale pour conserver une détection |
| `IMG_SIZE` | `640` | Taille de l'image utilisée pour l'inférence |
| `MAX_IMAGE_BYTES` | `10485760` | Taille maximale d'image acceptée (10 Mo) |

## Lancement

```powershell
uvicorn main:app --reload
```

Pour accepter les requêtes d'autres appareils du réseau (par exemple un montage avec une
ESP32-CAM), ajoute `--host 0.0.0.0` et autorise le port 8000 dans le pare-feu.

Documentation interactive : <http://localhost:8000/docs>

## Endpoints

| Méthode | Route | Description |
|---|---|---|
| GET | `/` | Message de bienvenue |
| GET | `/health` | État du serveur, chemin du modèle et noms des classes |
| POST | `/detect` | Détecte les objets dans une image en base64 (corps JSON) |
| POST | `/upload` | Détecte les objets dans un fichier envoyé (`?conf=` facultatif) |

### Exemple : `POST /detect`

Requête :

```json
{ "image": "<chaîne base64>", "conf": 0.4 }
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

`bbox` vaut `[x1, y1, x2, y2]` en pixels (coin haut-gauche et coin bas-droit).
`conf` est facultatif (entre 0 et 1) et remplace `CONF_THRESHOLD`.

### Codes d'erreur

| Code | Signification |
|---|---|
| 400 | Base64 invalide ou image illisible |
| 413 | Image plus grande que `MAX_IMAGE_BYTES` |
| 422 | Corps de requête invalide (champ manquant, `conf` hors limites) |

## Client de test

```powershell
python client.py chemin\vers\image.jpg --save resultat.jpg
python client.py chemin\vers\image.jpg --url http://192.168.1.20:8000 --conf 0.4
```

Lance `python client.py -h` pour voir toutes les options.

## Remarques

- La première requête est plus lente : le modèle « chauffe ». Les suivantes sont plus rapides.
- Si rien n'est détecté, essaie un seuil plus bas (`--conf 0.25`).