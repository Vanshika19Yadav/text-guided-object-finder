# nlp_parser.py
# Parses a plain-English instruction like "find the cat and the laptop"
# and returns a list of COCO label names that the user is asking for.
# Uses no external libraries — only Python's built-in string tools.

import string  # gives us string.punctuation: !"#$%&'()*+,-./:;<=>?@[\]^_`{|}~


# ---------------------------------------------------------------------------
# 1. THE 80 COCO LABELS
#    These are the exact object names that YOLOv8n knows.
#    COCO is the name of the large dataset the model was trained on.
# ---------------------------------------------------------------------------
COCO_LABELS = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
    "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv",
    "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush"
]


# ---------------------------------------------------------------------------
# 2. SYNONYM MAP
#    Maps everyday words a user might type to the correct COCO label name.
#    Keys are lowercase single words; values are COCO label strings.
# ---------------------------------------------------------------------------
SYNONYMS = {
    "mobile":      "cell phone",
    "phone":       "cell phone",
    "cellphone":   "cell phone",
    "bike":        "bicycle",
    "motorbike":   "motorcycle",
    "moto":        "motorcycle",
    "table":       "dining table",
    "sofa":        "couch",
    "television":  "tv",
    "monitor":     "tv",
    "plant":       "potted plant",
    "fridge":      "refrigerator",
    "doughnut":    "donut",
    "hotdog":      "hot dog",
    "spectacles":  "wine glass",   # intentionally narrow — see note in explanation
}


# ---------------------------------------------------------------------------
# 3. HELPER: simple singular conversion
#    Converts obvious English plurals to singular so "laptops" -> "laptop".
#    We handle a small set of tricky cases explicitly instead of stripping
#    every trailing 's', which would break words like "bus" or "skis".
# ---------------------------------------------------------------------------

# Words that end in 's' but are already singular — do NOT strip the 's'
_KEEP_AS_IS = {
    "bus", "skis", "scissors", "glasses", "binoculars", "lens",
    "press", "class", "grass", "moss", "news"
}

def _to_singular(word):
    """
    Converts a simple plural English word to its singular form.
    Only handles the most common cases relevant to COCO labels.
    Returns the word unchanged if no rule applies.
    """
    if word in _KEEP_AS_IS:
        return word  # protect known exceptions

    if word.endswith("ves"):        # knives -> knife, leaves -> leaf  (not needed for COCO but safe)
        return word[:-3] + "fe"
    if word.endswith("ies"):        # butterflies -> butterfly
        return word[:-3] + "y"
    if word.endswith("es") and len(word) > 4:
        # e.g. "benches" -> "bench", but be careful:
        # "boxes" -> "box", "buses" would be caught by _KEEP_AS_IS above
        core = word[:-2]
        if core.endswith(("ch", "sh", "ss", "x")):
            return core             # benches -> bench
        # otherwise just strip the 's' part below
        return word[:-1]            # e.g. "phones" -> "phone" (extra 'e' kept)
    if word.endswith("s") and not word.endswith("ss"):
        return word[:-1]            # cats -> cat, laptops -> laptop

    return word                     # no rule matched — return as-is


# ---------------------------------------------------------------------------
# 4. MAIN FUNCTION: parse_instruction
# ---------------------------------------------------------------------------

def parse_instruction(text):
    """
    Takes a plain-English instruction string and returns a list of COCO label
    names that were mentioned, with no duplicates, in the order first seen.

    Steps:
        1. Lowercase the entire string
        2. Remove punctuation
        3. Split into a list of words (tokenise)
        4. Convert simple plurals to singular
        5. Scan for two-word COCO phrases first (e.g. "dining table")
        6. Scan remaining words for single-word matches
        7. Apply synonym map
        8. Keep only valid COCO labels; preserve order; remove duplicates
    """

    # --- Step 1: Lowercase ---
    text = text.lower()

    # --- Step 2: Remove punctuation ---
    # str.maketrans builds a translation table; translate() applies it.
    # Every character in string.punctuation is replaced with None (deleted).
    text = text.translate(str.maketrans("", "", string.punctuation))

    # --- Step 3: Tokenise — split into individual words ---
    tokens = text.split()   # splits on any whitespace; returns a list of strings

    # --- Step 4: Convert plurals to singular ---
    tokens = [_to_singular(t) for t in tokens]

    # Build a quick-lookup version of COCO_LABELS so membership checks are fast
    coco_set = set(COCO_LABELS)

    found   = []        # results list (preserves order)
    seen    = set()     # tracks what we've already added (prevents duplicates)
    used    = set()     # tracks token indices consumed by a two-word match

    # --- Step 5: Check every consecutive pair of tokens for a two-word phrase ---
    # We do this BEFORE single-word matching so "dining table" is caught as a
    # whole phrase rather than matching "table" -> "dining table" via synonyms
    # (which would also work, but this is more direct and correct).
    for i in range(len(tokens) - 1):
        phrase = tokens[i] + " " + tokens[i + 1]   # e.g. "dining table"
        if phrase in coco_set:
            if phrase not in seen:
                found.append(phrase)
                seen.add(phrase)
            used.add(i)       # mark both tokens as consumed
            used.add(i + 1)

    # --- Step 6 & 7: Check each remaining single token ---
    for i, token in enumerate(tokens):
        if i in used:
            continue        # this token was already used in a two-word phrase

        # Apply synonym map first (e.g. "mobile" -> "cell phone")
        label = SYNONYMS.get(token, token)

        # Check if the result is a valid COCO label
        if label in coco_set:
            if label not in seen:
                found.append(label)
                seen.add(label)

    return found


# ---------------------------------------------------------------------------
# 5. TEST BLOCK
# ---------------------------------------------------------------------------
if __name__ == "__main__":

    tests = [
        {
            "input":    "Find the cat and the laptop",
            "expected": ["cat", "laptop"],
        },
        {
            "input":    "Please show me my mobile and bottle",
            "expected": ["cell phone", "bottle"],
        },
        {
            "input":    "Where are the laptops?",
            "expected": ["laptop"],
        },
        {
            "input":    "I want to see the dining table",
            "expected": ["dining table"],
        },
        {
            "input":    "find a bike, a car and a bike",
            "expected": ["bicycle", "car"],
        },
        {
            "input":    "hello how are you",
            "expected": [],
        },
    ]

    all_passed = True

    for test in tests:
        result = parse_instruction(test["input"])
        passed = result == test["expected"]
        status = "PASS" if passed else "FAIL"
        if not passed:
            all_passed = False

        print(f"[{status}]")
        print(f"  Input    : {test['input']}")
        print(f"  Expected : {test['expected']}")
        print(f"  Got      : {result}")
        print()

    if all_passed:
        print("All tests passed.")
    else:
        print("Some tests FAILED — check the lines marked FAIL above.")
