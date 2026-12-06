# test_pipeline.py
# Wires the full pipeline together and tests it end-to-end:
#   1. Parse the user's instruction  (nlp_parser.py)
#   2. Detect all objects in the image  (detector.py -> detect_objects)
#   3. Filter detections to what the user asked for  (detector.py -> filter_detections)
#
# Run once with:  python test_pipeline.py

import os
from detector    import load_model, detect_objects, filter_detections
from nlp_parser  import parse_instruction

# ---------------------------------------------------------------------------
# SETUP: load model and run detection ONCE
# We do this outside the test loop so we don't reload the model 6 times.
# Detection is also run once and reused — the raw detections don't change.
# ---------------------------------------------------------------------------

IMAGE_PATH = "sample_images/test1.jpg"

if not os.path.exists(IMAGE_PATH):
    print(f"ERROR: Test image not found at '{IMAGE_PATH}'.")
    print("Please add a photo named test1.jpg inside sample_images/ and re-run.")
    exit()   # stop the script cleanly if the image is missing

print("Loading model ...")
model = load_model()   # loads yolov8n.pt (downloads it on first run)
print("Model loaded.\n")

print(f"Running detection on '{IMAGE_PATH}' ...")
all_detections = detect_objects(model, IMAGE_PATH)   # detect everything in the image

# Show the raw detections so we can see what the model found before filtering
print(f"Raw detections ({len(all_detections)} object(s) found by YOLO):")
for d in all_detections:
    print(f"  {d['label']:20s}  confidence={d['confidence']}")
print()

# ---------------------------------------------------------------------------
# TESTS: define each test case as a small dictionary
# Each entry has:
#   "instruction"    : the user's plain-English text
#   "min_confidence" : optional lower bound on confidence (default 0.0)
# ---------------------------------------------------------------------------

test_cases = [
    {
        "instruction":    "find the person and the laptop",
        "min_confidence": 0.0,   # accept any confidence
    },
    {
        "instruction":    "show me the book",
        "min_confidence": 0.0,
    },
    {
        "instruction":    "show me the book",
        "min_confidence": 0.5,   # same instruction, stricter threshold
    },
    {
        "instruction":    "find the jumping rope",   # not a COCO label
        "min_confidence": 0.0,
    },
    {
        "instruction":    "find the cat",
        "min_confidence": 0.0,
    },
    {
        "instruction":    "hello how are you",   # no object words at all
        "min_confidence": 0.0,
    },
]

# ---------------------------------------------------------------------------
# RUN EACH TEST
# ---------------------------------------------------------------------------

for i, test in enumerate(test_cases, start=1):
    instruction    = test["instruction"]
    min_confidence = test["min_confidence"]

    # Step 1 — parse the instruction into a list of COCO label names
    wanted_labels = parse_instruction(instruction)

    # Step 2 — filter the already-computed detections
    # We pass min_confidence only when it is not the default 0.0
    # so the output label shows "default" vs "custom threshold"
    results = filter_detections(all_detections, wanted_labels, min_confidence)

    # --- Print the results for this test ---
    print(f"Test {i}")
    print(f"  Instruction    : \"{instruction}\"")

    # Show min_confidence only when it matters (not the default)
    if min_confidence > 0.0:
        print(f"  Min confidence : {min_confidence}")

    print(f"  Parsed labels  : {wanted_labels}")

    if results:
        print(f"  Matches found  :")
        for r in results:
            print(f"    {r['label']:20s}  confidence={r['confidence']}")
    else:
        # Explain WHY nothing was found — the reason differs by case
        if not wanted_labels:
            print("  Matches found  : none  (no recognisable object names in instruction)")
        elif min_confidence > 0.0:
            print(f"  Matches found  : none  (no detections above confidence {min_confidence})")
        else:
            print("  Matches found  : none  (object not detected in this image)")
    print()
