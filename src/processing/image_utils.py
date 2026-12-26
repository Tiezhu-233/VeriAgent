import os

import cv2
import numpy as np
import pytesseract
from pytesseract import Output

pytesseract.pytesseract.tesseract_cmd = os.getenv("TESSERACT_CMD") or "tesseract"


def blur_region(img, x, y, w, h, ksize=35):
    roi = img[y : y + h, x : x + w]
    blur = cv2.GaussianBlur(roi, (ksize, ksize), 0)
    img[y : y + h, x : x + w] = blur
    return img


def blur_truth_label(input_path, output_path, regions=None):
    """
    模糊文本：TRUE, FALSE, PARTLY TRUE, etc.
    增强：强力模糊大字 FALSE（如粉红色背景）
    """
    img = cv2.imread(input_path)
    if img is None:
        print("Failed to read:", input_path)
        return False

    # 保留一份原图用于颜色检测（避免 OCR 模糊影响颜色识别）
    original_img = img.copy()

    # -----------------------------
    # 1. OCR 检测所有文字（TRUE / FALSE 等）
    # -----------------------------
    d = pytesseract.image_to_data(img, output_type=Output.DICT)

    found = False
    keywords = ["TRUE", "FALSE", "PARTLY", "CORRECT", "MISLEADING", "ACCURATE"]

    for i, word in enumerate(d["text"]):
        if not word:
            continue

        txt = word.strip().upper()

        if txt.strip(".,!:") in keywords:
            x, y, bw, bh = (d["left"][i], d["top"][i], d["width"][i], d["height"][i])
            img = blur_region(img, x, y, bw, bh, ksize=55)
            if regions is not None:
                regions.append({"box": [x, y, bw, bh], "reason": "label_text", "version": "v2"})
            found = True

    # -----------------------------
    # 2. 检测大粉红 FALSE 背景 (只在 original_img 上做)
    # -----------------------------
    hsv = cv2.cvtColor(original_img, cv2.COLOR_BGR2HSV)

    # 粉色范围（H 145~165）
    lower_pink = np.array([145, 50, 50])
    upper_pink = np.array([165, 255, 255])
    mask = cv2.inRange(hsv, lower_pink, upper_pink)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for c in contours:
        x, y, w, h = cv2.boundingRect(c)

        # 大尺寸粉框才模糊
        if w > 100 and h > 60:
            if regions is not None:
                regions.append({"box": [x, y, w, h], "reason": "label_background", "version": "v2"})
            img = blur_region(img, x, y, w, h, ksize=101)
            found = True

    if not cv2.imwrite(output_path, img):
        raise OSError("image write failed")
    return found
