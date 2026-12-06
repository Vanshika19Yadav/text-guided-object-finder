# app.py
# Redesigned Streamlit UI for Text-Guided Object Finder.
# Two modes: "Find Specific Objects" (NLP + filter) and "Detect Everything".
# Supports multiple uploaded images and shows an aggregated bar chart at the end.

import streamlit as st
from PIL import Image, ImageDraw          # open images and draw boxes on them
from detector   import (load_model, detect_objects,
                        filter_detections, summarize_detections)
from nlp_parser import parse_instruction


# ---------------------------------------------------------------------------
# COLOUR PALETTE  (used in "Detect Everything" mode)
# Each unique label gets its own colour from this list, cycling if needed.
# These are standard CSS / HTML colour name strings that Pillow understands.
# ---------------------------------------------------------------------------
BOX_COLOURS = [
    "#b081ff",  # purple  (matches the theme's primary colour)
    "#ff6b6b",  # coral red
    "#4ecdc4",  # teal
    "#ffd93d",  # yellow
    "#6bcb77",  # green
    "#4d96ff",  # blue
    "#ff922b",  # orange
    "#f06595",  # pink
]


# ---------------------------------------------------------------------------
# MODEL SIZE OPTIONS
# Maps the friendly label the user sees to the actual weights filename.
# All three models know the same 80 COCO object types.
# ---------------------------------------------------------------------------
MODEL_OPTIONS = {
    "Nano (fast)":       "yolov8n.pt",
    "Small (balanced)":  "yolov8s.pt",
    "Medium (accurate)": "yolov8m.pt",
}


# ---------------------------------------------------------------------------
# CACHED MODEL LOADER  —  keyed by model_name
# Each model size is cached separately: switching from Nano to Small loads
# Small once, then reuses the cached copy on every subsequent rerun.
# The argument `model_name` acts as the cache key — Streamlit stores one
# cached result per unique value of model_name.
# ---------------------------------------------------------------------------
@st.cache_resource
def get_model(model_name):
    return load_model(model_name)


# ---------------------------------------------------------------------------
# HELPER: draw boxes on a PIL image and return the annotated copy
# ---------------------------------------------------------------------------
def draw_boxes(pil_image, detections, label_to_colour):
    """
    Draws a bounding box and label text for each detection.

    Parameters:
        pil_image       : original PIL Image (not modified — we work on a copy)
        detections      : list of detection dicts {"label", "confidence", "box"}
        label_to_colour : dict mapping label string -> hex colour string

    Returns:
        A new PIL Image with boxes drawn on it.
    """
    result_img = pil_image.copy().convert("RGB")
    draw       = ImageDraw.Draw(result_img)

    for d in detections:
        x1, y1, x2, y2 = d["box"]
        colour          = label_to_colour.get(d["label"], "#ffffff")
        label_text      = f"{d['label']} {d['confidence']}"

        # Draw the rectangle border around the detected object
        draw.rectangle([x1, y1, x2, y2], outline=colour, width=3)

        # Draw a small filled rectangle so the label text is readable
        text_bg_x2 = x1 + len(label_text) * 8
        draw.rectangle([x1, y1 - 18, text_bg_x2, y1], fill=colour)
        draw.text((x1 + 2, y1 - 17), label_text, fill="black")

    return result_img


# ---------------------------------------------------------------------------
# HEADER  —  gradient title via a tiny HTML/CSS block
# st.markdown() renders HTML when unsafe_allow_html=True.
# The <style> tag injects CSS just for this element.
# ---------------------------------------------------------------------------
st.markdown("""
<style>
.gradient-title {
    font-size: 2.6rem;
    font-weight: 800;
    background: linear-gradient(90deg, #b081ff 0%, #4ecdc4 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0;
}
.subtitle {
    font-size: 1rem;
    color: #a09ec0;
    margin-top: 0.2rem;
    margin-bottom: 1.5rem;
}
</style>
<p class="gradient-title">Text-Guided Object Finder</p>
<p class="subtitle">Upload photos, describe what you want to find, and the app highlights only those objects.</p>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# MODE SELECTOR
# st.radio() creates a row of clickable options and returns the chosen one.
# ---------------------------------------------------------------------------
mode = st.radio(
    "Mode",
    options=["Find Specific Objects", "Detect Everything"],
    horizontal=True,        # display the two options side by side
)

# Show the instruction box only in the first mode
instruction = ""
if mode == "Find Specific Objects":
    instruction = st.text_input(
        "What do you want to find?",
        placeholder="e.g. find the person and the laptop",
    )


# ---------------------------------------------------------------------------
# SHARED WIDGETS  (visible in both modes)
# ---------------------------------------------------------------------------

# Model size selector — returns the friendly label string the user chose
selected_label = st.selectbox(
    "Model size",
    options=list(MODEL_OPTIONS.keys()),   # ["Nano (fast)", "Small (balanced)", "Medium (accurate)"]
    index=0,                              # default to the first option: Nano
)
# Look up the filename that corresponds to the chosen label
selected_model = MODEL_OPTIONS[selected_label]

# One-line caption explaining the trade-off
st.caption(
    "A bigger model is slower but usually more accurate. "
    "All sizes know the same 80 object types."
)

uploaded_files = st.file_uploader(
    "Upload one or more images",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True,   # allows the user to select several files at once
)

min_confidence = st.slider(
    "Minimum confidence",
    min_value=0.0,
    max_value=1.0,
    value=0.40,
    step=0.05,
)

find_button = st.button("Find Objects")


# ---------------------------------------------------------------------------
# MAIN LOGIC  —  runs only when the button is clicked
# ---------------------------------------------------------------------------
if find_button:

    # --- Guard: no images uploaded ---
    if not uploaded_files:
        st.warning("Please upload at least one image.")

    # --- Guard: "Find Specific Objects" mode with no instruction typed ---
    elif mode == "Find Specific Objects" and instruction.strip() == "":
        st.warning("Please type an instruction, e.g. 'find the cat and the laptop'.")

    else:
        # Parse the instruction once (only relevant in mode 1)
        wanted_labels = []
        if mode == "Find Specific Objects":
            wanted_labels = parse_instruction(instruction)

            # Guard: instruction had no recognisable COCO object names
            if not wanted_labels:
                st.info(
                    "No recognisable object names found in your instruction. "
                    "This app knows 80 common objects (people, animals, furniture, vehicles, etc.). "
                    "Try something like 'find the cat and the laptop'."
                )
                st.stop()   # halt the rest of the script for this run

        # Load the model for the selected size (returned instantly from cache
        # if this model has already been loaded once during this session)
        model = get_model(selected_model)

        # This dictionary will collect counts across ALL images for the final chart.
        # Structure: { "label": total_count, ... }
        global_counts = {}

        # ---------------------------------------------------------------
        # LOOP OVER EVERY UPLOADED IMAGE
        # ---------------------------------------------------------------
        for uploaded_file in uploaded_files:

            # Open the uploaded file as a PIL Image
            pil_image = Image.open(uploaded_file)

            st.markdown(f"---\n### {uploaded_file.name}")

            # Step 1: detect all objects in this image
            all_detections = detect_objects(model, pil_image)

            # Step 2: decide which detections to show based on mode
            if mode == "Find Specific Objects":
                display_detections = filter_detections(
                    all_detections, wanted_labels, min_confidence
                )
            else:
                # "Detect Everything": keep all detections above the threshold
                # filter_detections with an empty wanted_labels would return [],
                # so we filter manually here using just the confidence check.
                display_detections = [
                    d for d in all_detections
                    if d["confidence"] >= min_confidence
                ]

            # --- Guard: objects understood but nothing found in this image ---
            if not display_detections:
                if mode == "Find Specific Objects":
                    st.info(
                        f"Looking for: {wanted_labels} — none found in this image "
                        "at the current confidence level. Try lowering the slider."
                    )
                else:
                    st.info(
                        "No objects detected in this image at the current confidence level. "
                        "Try lowering the slider."
                    )
                continue   # skip to the next image

            # Step 3: assign a colour to each unique label
            # In mode 1 all boxes are lime green (one target set).
            # In mode 2 each label type gets its own colour from BOX_COLOURS.
            if mode == "Find Specific Objects":
                label_to_colour = {lbl: "#b081ff" for lbl in wanted_labels}
            else:
                unique_labels   = sorted(set(d["label"] for d in display_detections))
                label_to_colour = {
                    lbl: BOX_COLOURS[i % len(BOX_COLOURS)]
                    for i, lbl in enumerate(unique_labels)
                }

            # Step 4: draw bounding boxes
            result_img = draw_boxes(pil_image, display_detections, label_to_colour)

            # Step 5: show original and result side by side
            col1, col2 = st.columns(2)
            with col1:
                st.caption("Original")
                st.image(pil_image, use_container_width=True)
            with col2:
                st.caption("Detected")
                st.image(result_img, use_container_width=True)

            # Step 6: summary stats for this image
            summary = summarize_detections(display_detections)

            total_objects   = sum(s["count"] for s in summary.values())
            different_types = len(summary)

            # st.metric shows a big number with a label — good for quick stats
            m1, m2 = st.columns(2)
            m1.metric("Total objects",   total_objects)
            m2.metric("Different types", different_types)

            # Per-image table
            table_rows = [
                {
                    "Object":          lbl,
                    "Count":           s["count"],
                    "Best confidence": s["best_confidence"],
                }
                for lbl, s in summary.items()
            ]
            st.table(table_rows)

            # Step 7: accumulate counts into the global dict for the final chart
            for lbl, s in summary.items():
                global_counts[lbl] = global_counts.get(lbl, 0) + s["count"]

        # ---------------------------------------------------------------
        # OVERALL BAR CHART  (shown after all images are processed)
        # Only shown if at least one image produced detections.
        # ---------------------------------------------------------------
        if global_counts:
            st.markdown("---")
            st.subheader("Overall object counts (all images)")

            # st.bar_chart expects a dict or a DataFrame.
            # We pass a dict: keys become X-axis labels, values become bar heights.
            st.bar_chart(global_counts)
