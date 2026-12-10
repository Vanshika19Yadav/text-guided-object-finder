# ui_helpers.py
# Small helper data and functions used by app.py.
# Keeping them here means app.py stays focused on layout and flow.

# ---------------------------------------------------------------------------
# EMOJI DICTIONARY
# Maps COCO label names to a relevant emoji for display in result cards.
# Any label not listed here gets the DEFAULT_EMOJI fallback.
# ---------------------------------------------------------------------------

DEFAULT_EMOJI = "🔍"

LABEL_EMOJI = {
    # People & body
    "person":           "🧑",
    # Vehicles
    "bicycle":          "🚲",
    "car":              "🚗",
    "motorcycle":       "🏍️",
    "airplane":         "✈️",
    "bus":              "🚌",
    "train":            "🚆",
    "truck":            "🚚",
    "boat":             "⛵",
    # Outdoor / street
    "traffic light":    "🚦",
    "fire hydrant":     "🚒",
    "stop sign":        "🛑",
    "parking meter":    "🅿️",
    "bench":            "🪑",
    # Animals
    "bird":             "🐦",
    "cat":              "🐱",
    "dog":              "🐶",
    "horse":            "🐴",
    "sheep":            "🐑",
    "cow":              "🐄",
    "elephant":         "🐘",
    "bear":             "🐻",
    "zebra":            "🦓",
    "giraffe":          "🦒",
    # Accessories
    "backpack":         "🎒",
    "umbrella":         "☂️",
    "handbag":          "👜",
    "tie":              "👔",
    "suitcase":         "🧳",
    # Sports
    "frisbee":          "🥏",
    "skis":             "🎿",
    "snowboard":        "🏂",
    "sports ball":      "⚽",
    "kite":             "🪁",
    "baseball bat":     "⚾",
    "baseball glove":   "🧤",
    "skateboard":       "🛹",
    "surfboard":        "🏄",
    "tennis racket":    "🎾",
    # Kitchen / food
    "bottle":           "🍾",
    "wine glass":       "🍷",
    "cup":              "☕",
    "fork":             "🍴",
    "knife":            "🔪",
    "spoon":            "🥄",
    "bowl":             "🥣",
    "banana":           "🍌",
    "apple":            "🍎",
    "sandwich":         "🥪",
    "orange":           "🍊",
    "broccoli":         "🥦",
    "carrot":           "🥕",
    "hot dog":          "🌭",
    "pizza":            "🍕",
    "donut":            "🍩",
    "cake":             "🎂",
    # Furniture / indoors
    "chair":            "🪑",
    "couch":            "🛋️",
    "potted plant":     "🪴",
    "bed":              "🛏️",
    "dining table":     "🍽️",
    "toilet":           "🚽",
    # Electronics
    "tv":               "📺",
    "laptop":           "💻",
    "mouse":            "🖱️",
    "remote":           "📡",
    "keyboard":         "⌨️",
    "cell phone":       "📱",
    "microwave":        "📦",
    "oven":             "🍳",
    "toaster":          "🍞",
    "sink":             "🚰",
    "refrigerator":     "🧊",
    # Misc
    "book":             "📖",
    "clock":            "🕐",
    "vase":             "🏺",
    "scissors":         "✂️",
    "teddy bear":       "🧸",
    "hair drier":       "💨",
    "toothbrush":       "🪥",
}


# ---------------------------------------------------------------------------
# SCENE SUMMARY
# Turns the summary dict from summarize_detections() into a friendly sentence.
#
# Input example:
#   {"person": {"count": 1, "best_confidence": 0.92},
#    "potted plant": {"count": 4, "best_confidence": 0.78},
#    "cup": {"count": 2, "best_confidence": 0.85}}
#
# Output:
#   "I can see 1 person, 4 potted plants, 2 cups and 1 laptop."
# ---------------------------------------------------------------------------

# Words that need a special plural form (can't just add 's')
_IRREGULAR_PLURALS = {
    "person":   "people",
    "knife":    "knives",
    "leaf":     "leaves",
    "mouse":    "mice",
}

# Words that are already plural or don't change (e.g. "skis" is already plural)
_UNCOUNTABLE = {"skis", "scissors", "binoculars"}


def _pluralise(word, count):
    """
    Returns the correctly pluralised form of a COCO label for a given count.
    Only called when count != 1.
    """
    if word in _UNCOUNTABLE:
        return word                          # "2 scissors" not "2 scissorss"
    if word in _IRREGULAR_PLURALS:
        return _IRREGULAR_PLURALS[word]      # "2 people" not "2 persons"
    if word.endswith(("s", "sh", "ch", "x", "z")):
        return word + "es"                   # "benches", "boxes"
    if word.endswith("y") and not word[-2] in "aeiou":
        return word[:-1] + "ies"            # "berry" -> "berries" (not needed for COCO but safe)
    return word + "s"                        # default: just add 's'


def scene_summary(summary_dict):
    """
    Converts a summary dict (from summarize_detections) into a readable sentence.

    Returns a polite fallback string if summary_dict is empty.
    """
    if not summary_dict:
        return "Nothing recognised in this image at the current confidence level."

    # Build a list of phrases like "1 person", "4 potted plants", "2 cups"
    phrases = []
    for label, stats in summary_dict.items():
        count = stats["count"]
        # Pluralise the label only when count is more than 1
        display = _pluralise(label, count) if count > 1 else label
        phrases.append(f"{count} {display}")

    # Join phrases with commas, but use "and" before the last one
    if len(phrases) == 1:
        joined = phrases[0]
    elif len(phrases) == 2:
        joined = f"{phrases[0]} and {phrases[1]}"
    else:
        # "1 person, 4 potted plants, 2 cups and 1 laptop"
        joined = ", ".join(phrases[:-1]) + f" and {phrases[-1]}"

    return f"I can see {joined}."
