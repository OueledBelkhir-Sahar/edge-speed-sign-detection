import cv2
from trigger import find_candidates, red_mask

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)          # 0 = webcam par défaut
while True:
    ok, frame = cap.read()
    if not ok:
        break

    boxes = find_candidates(frame)
    for (x, y, w, h) in boxes:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)  # jaune en BGR

    cv2.imshow("stream", frame)
    cv2.imshow("mask", red_mask(frame))  # fenêtre de debug : ce que voit le filtre

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release() #eteint webcam
cv2.destroyAllWindows() #fermer proprement la fenetre stream