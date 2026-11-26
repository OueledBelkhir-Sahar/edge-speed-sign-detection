import cv2
from trigger import find_candidates, red_mask
import threading #permet d'envoyer l'image en parallèle de la vidéo
import time
import requests

URL = "http://localhost:8000/upload"
COOLDOWN = 1.0 #1 seconde minimum entre deux envois
DISPLAY_TIME = 2.0 #on garde la détection affichée (2 s)

#dictionnaire partagé entre la boucle principale et le thread d'envoi
state = {"busy": False, "last_sent": 0.0, "objects": [], "shown_at": 0.0}

def send(frame):
    state["busy"] = True
    try:
        #Convertit l'image brute en un fichier image compressé à qualité du 85% jpg
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            return
        t0 = time.perf_counter()
        r = requests.post(
            URL,
            files={"file": ("capture.jpg", buf.tobytes(), "image/jpeg")},
            timeout=10, #u bout de 10 secondes sans réponse libère state["busy"]
        )
        r.raise_for_status() #déclenche une erreur Python si le serveur a renvoyé un code d'échec
        data = r.json()
        elapsed = time.perf_counter() - t0 #Calcule la durée totale

        state["objects"] = data["objects"]
        state["shown_at"] = time.time()

        names = []
        for o in data["objects"]:
            texte = f"{o['class_name']} ({o['confidence']:.2f})"
            names.append(texte)

        print(f"[{elapsed:.3f}s total | {data['processing_time']:.3f}s modèle] "
              f"{data['count']} objet(s): {names}")
    except requests.RequestException as e:
        print("Erreur d'envoi :", e)
    finally:
        state["busy"] = False

def try_send(frame):
    now = time.time()
    if state["busy"] or now - state["last_sent"] < COOLDOWN:
        return
    state["last_sent"] = now
    #rée un ouvrier parallèle (un thread secondaire) pour exécuter send en arrière-plan pendant que la webcam continue de tourner fluidement.
    threading.Thread(target=send, args=(frame.copy(),), daemon=True).start() #daemon=True: Python fermera immédiatement l'application sans attendre la fin du thread.

def draw_detections(frame):
    if time.time() - state["shown_at"] > DISPLAY_TIME: #passe 2 seconde
        return
    for o in state["objects"]:
        x1, y1, x2, y2 = map(int, o["bbox"])#converti en entier pour opencv accepte
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 2)
        label = f"{o['class_name']} {o['confidence']:.2f}"
        cv2.putText(frame, label, (x1, max(y1 - 8, 15)), #force le texte à rester à au moins 15 pixels du bord supérieur
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2) #police de taille 0.6


cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)          # 0 = webcam par défaut
while True:
    ok, frame = cap.read()
    if not ok:
        break

    boxes = find_candidates(frame)
    if boxes:
        try_send(frame)  # avant de dessiner sur frame

    for (x, y, w, h) in boxes:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)  # jaune en BGR
    draw_detections(frame)  # vert = résultat du modèle

    cv2.imshow("stream", frame)
    cv2.imshow("mask", red_mask(frame))  # fenêtre de debug : ce que voit le filtre

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord("s"):  # envoi manuel pour tester
        try_send(frame)

cap.release() #eteint webcam
cv2.destroyAllWindows() #fermer proprement la fenetre stream