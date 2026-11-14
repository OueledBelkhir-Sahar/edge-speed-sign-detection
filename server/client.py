"""
Test client: sends an image to the API and prints the detections.

Usage:
    python client.py path/to/image.jpg
    python client.py path/to/image.jpg --save result.jpg
    python client.py image.jpg --url http://192.168.1.20:8000 --conf 0.4
"""

import argparse
import base64
import sys

import cv2
import requests


def main():
    parser = argparse.ArgumentParser(description="Detection API client")
    parser.add_argument("image", help="path of the image to send")
    parser.add_argument("--url", default="http://localhost:8000", help="server address")
    parser.add_argument("--conf", type=float, default=None, help="confidence threshold (0-1)")
    parser.add_argument("--save", default=None, help="save the annotated image")
    args = parser.parse_args()

    # 1) check that the server answers (GET)
    try:
        print("GET / ->", requests.get(f"{args.url}/", timeout=5).json())
    except requests.RequestException as e:
        sys.exit(f"Server unreachable: {e}")

    # 2) read the image and encode it in base64
    with open(args.image, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")

    payload = {"image": b64}
    if args.conf is not None:
        payload["conf"] = args.conf

    # 3) send the POST request
    resp = requests.post(f"{args.url}/detect", json=payload, timeout=30)
    if resp.status_code != 200:
        sys.exit(f"Error {resp.status_code}: {resp.text}")
    data = resp.json()

    # 4) display the result
    print(f"\n{data['count']} object(s) detected in {data['processing_time']} s")
    for obj in data["objects"]:
        print(f"  - {obj['class_name']:<20} conf={obj['confidence']:.2f}  bbox={obj['bbox']}")

    # 5) draw the boxes (optional)
    if args.save:
        img = cv2.imread(args.image)
        for obj in data["objects"]:
            x1, y1, x2, y2 = map(int, obj["bbox"])
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 0), 2)
            label = f"{obj['class_name']} {obj['confidence']:.2f}"
            cv2.putText(img, label, (x1, max(y1 - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 2)
        cv2.imwrite(args.save, img)
        print(f"Annotated image saved: {args.save}")


if __name__ == "__main__":
    main()