import cv2
import numpy as np

#isole la couleur rouge
def red_mask(frame):
    """Renvoie une image noir et blanc : blanc là où il y a du rouge."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    low = cv2.inRange(hsv, (0, 100, 80), (10, 255, 255))
    high = cv2.inRange(hsv, (170, 100, 80), (180, 255, 255))
    mask = low | high                                   # on combine les deux plages
    kernel = np.ones((3, 3), np.uint8)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)   # supprime les petits points


def find_candidates(frame, min_area=400, min_circularity=0.6):
    """Renvoie la liste des boîtes (x, y, w, h) de formes rouges à peu près rondes."""
    mask = red_mask(frame)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for c in contours:
        area = cv2.contourArea(c)
        perimeter = cv2.arcLength(c, True) #calcule la longueur total du bord du conteur • (True précise que la forme est bien fermée sur elle-même).
        if area < min_area or perimeter == 0:
            continue
        circularity = 4 * np.pi * area / (perimeter * perimeter)
        if circularity >= min_circularity:
            boxes.append(cv2.boundingRect(c))
    return boxes