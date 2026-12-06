# detector.py
# This file handles all object detection using the YOLOv8n pretrained model.
# It provides four functions:
#   - load_model()            : loads a YOLOv8 model by name (nano / small / medium)
#   - detect_objects()        : runs the model on an image (file path OR PIL image)
#   - filter_detections()     : keeps only the objects the user asked for
#   - summarize_detections()  : counts detections and finds best confidence per label


from ultralytics import YOLO   # The ultralytics library gives us easy access to YOLOv8
from PIL import Image          # PIL (Pillow) lets us work with image objects in Python


def load_model(model_name="yolov8n.pt"):
    """
    Loads a pretrained YOLOv8 model.

    Parameter:
        model_name : filename of the weights file to load.
                     Defaults to "yolov8n.pt" (nano) so all existing code
                     that calls load_model() with no argument still works.
                     Other valid values: "yolov8s.pt", "yolov8m.pt".
                     If the file is not on your machine, ultralytics downloads
                     it automatically on the first call.

    Returns the loaded model object.
    """
    model = YOLO(model_name)   # pass the filename straight to YOLO()
    return model


def detect_objects(model, image_source):
    """
    Runs object detection on a single image.

    Parameters:
        model        : the YOLO model returned by load_model()
        image_source : EITHER a file path string (e.g. "sample_images/test1.jpg")
                       OR a PIL Image object (what Streamlit gives us after upload).
                       YOLO accepts both — we just pass it straight through.

    Returns:
        A list of dictionaries. Each dictionary describes one detected object:
        {
            "label"      : the object name as a string, e.g. "cat"
            "confidence" : how sure the model is, rounded to 2 decimal places, e.g. 0.87
            "box"        : a tuple of four integers (x1, y1, x2, y2)
                           x1,y1 = top-left corner of the bounding box
                           x2,y2 = bottom-right corner of the bounding box
        }
    """

    # If a PIL Image is passed in, make sure it is in RGB mode.
    # Uploaded images can be RGBA (with a transparency channel) or other modes.
    # YOLO expects plain RGB, so we convert just in case.
    if isinstance(image_source, Image.Image):
        image_source = image_source.convert("RGB")

    # Run inference — feed the image (path or PIL object) to the model
    # verbose=False silences the extra progress text YOLO prints by default
    results = model(image_source, verbose=False)

    # 'results' is a list with one entry per image we gave the model.
    # We only gave it one image, so we grab results[0].
    result = results[0]

    # result.boxes contains all the detected bounding boxes
    # result.names is a dictionary that maps a number to a label, e.g. {0: "person", 15: "cat"}
    detections = []  # We will fill this list and return it

    for box in result.boxes:
        # box.cls is the class ID (a number).  int() converts it from a tensor to a plain integer.
        # A tensor is just a container that PyTorch uses for numbers — think of it as a fancy number.
        class_id = int(box.cls)

        # Look up the human-readable name using the class ID
        label = result.names[class_id]

        # box.conf is the confidence score — also a tensor, so we convert it to a float
        confidence = round(float(box.conf), 2)

        # box.xyxy gives the bounding box as [x1, y1, x2, y2] in pixel coordinates
        # .tolist() converts the tensor into a plain Python list of numbers
        x1, y1, x2, y2 = box.xyxy[0].tolist()

        # Round the pixel coordinates to whole numbers (they can come back as decimals)
        box_coords = (int(x1), int(y1), int(x2), int(y2))

        # Build the dictionary for this one detection and add it to our list
        detections.append({
            "label":      label,
            "confidence": confidence,
            "box":        box_coords
        })

    return detections


def filter_detections(detections, wanted_labels, min_confidence=0.0):
    """
    Filters a list of detections down to only the objects the user asked for.

    Parameters:
        detections     : the list of dicts returned by detect_objects()
        wanted_labels  : the list of COCO label strings returned by parse_instruction()
        min_confidence : only keep detections at or above this confidence score.
                         Default is 0.0, which means "keep everything that matches".

    Returns:
        A filtered list of detection dictionaries.
        Returns an empty list immediately if wanted_labels is empty,
        because the user didn't ask for anything specific.
    """

    # If the parser found no recognisable labels in the instruction,
    # there is nothing to look for — return empty straight away.
    if not wanted_labels:
        return []

    filtered = []  # we will collect matching detections here

    for detection in detections:
        # Condition 1: the detected label must be one the user asked for
        label_matches = detection["label"] in wanted_labels

        # Condition 2: the model must be confident enough about this detection
        confidence_ok = detection["confidence"] >= min_confidence

        # Only keep the detection if BOTH conditions are true
        if label_matches and confidence_ok:
            filtered.append(detection)

    return filtered


def summarize_detections(detections):
    """
    Counts how many times each label appears and records the highest
    confidence seen for that label.

    Parameter:
        detections : a list of detection dicts from detect_objects()
                     (or the filtered subset from filter_detections())

    Returns:
        A dictionary keyed by label name, e.g.:
        {
            "person": {"count": 2, "best_confidence": 0.92},
            "laptop": {"count": 1, "best_confidence": 0.85},
        }
        Returns an empty dict if detections is empty.
    """
    summary = {}   # we build this up label by label

    for d in detections:
        lbl = d["label"]

        if lbl not in summary:
            # First time we see this label — create its entry
            summary[lbl] = {"count": 0, "best_confidence": 0.0}

        summary[lbl]["count"] += 1   # increment the counter

        # Keep whichever confidence score is higher
        summary[lbl]["best_confidence"] = max(
            summary[lbl]["best_confidence"],
            d["confidence"]
        )

    return summary


# ---------------------------------------------------------------------------
# TEST BLOCK
# This block only runs when you execute this file directly with Python.
# It will NOT run when another file imports detector.py — that's what the
# 'if __name__ == "__main__":' guard means.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import os

    TEST_IMAGE = "sample_images/test1.jpg"

    # Check that the test image actually exists before we try to run detection
    if not os.path.exists(TEST_IMAGE):
        print(f"Test image not found at '{TEST_IMAGE}'.")
        print("Please add a photo named test1.jpg inside the sample_images folder and try again.")
    else:
        print("Loading YOLOv8n model ...")
        model = load_model()
        print("Model loaded.\n")

        print(f"Running detection on '{TEST_IMAGE}' ...\n")
        detections = detect_objects(model, TEST_IMAGE)

        if len(detections) == 0:
            print("No objects detected in this image.")
        else:
            print(f"Found {len(detections)} object(s):\n")
            for d in detections:
                print(f"  Label      : {d['label']}")
                print(f"  Confidence : {d['confidence']}")
                print(f"  Box        : {d['box']}")
                print()
