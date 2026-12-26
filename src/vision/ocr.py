def recognize(path, timeout, command=None):
    import pytesseract
    from PIL import Image

    if command:
        pytesseract.pytesseract.tesseract_cmd = command
    with Image.open(path) as image:
        data = pytesseract.image_to_data(
            image, timeout=timeout, output_type=pytesseract.Output.DICT
        )
    return [
        {
            "text": word,
            "box": [data[k][n] for k in ("left", "top", "width", "height")],
            "confidence": float(data["conf"][n]),
        }
        for n, word in enumerate(data["text"])
        if word.strip()
    ]
