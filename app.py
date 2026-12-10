# app.py  —  SceneSense AI
# Layout and flow only. Detection logic lives in detector.py;
# NLP logic lives in nlp_parser.py; display helpers in ui_helpers.py;
# video helpers in video_utils.py; all CSS is in style.css.

import io
import csv
import os
import base64          # encodes the SVG bytes so we can embed them in HTML

import streamlit as st
from PIL import Image, ImageDraw

from detector    import (load_model, detect_objects,
                         filter_detections, summarize_detections)
from nlp_parser  import parse_instruction
from ui_helpers  import LABEL_EMOJI, DEFAULT_EMOJI, scene_summary
from video_utils import (save_upload_to_temp, get_video_info,
                         analyse_video, summarize_video,
                         render_annotated_video)
import pandas as pd
import altair as alt

# ── Page config ──────────────────────────────────────────────────────────────
# Must be the FIRST Streamlit call in the script.
# page_icon accepts a PIL Image object — we load the 32px favicon PNG.
_favicon = Image.open("assets/favicon.png")
st.set_page_config(
    page_title = "SceneSense AI",
    page_icon  = _favicon,         # shows in the browser tab
    layout     = "wide",
)

# ── Inject CSS ────────────────────────────────────────────────────────────────
with open("style.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ── Read SVG logo once and encode it for inline HTML use ─────────────────────
# base64.b64encode() converts the raw SVG bytes into a string of safe
# ASCII characters.  We embed that string in an <img src="data:..."> tag
# so the browser renders the SVG without needing to load a separate file.
with open("assets/logo.svg", "rb") as f:
    _logo_b64 = base64.b64encode(f.read()).decode()
_LOGO_DATA_URI = f"data:image/svg+xml;base64,{_logo_b64}"


# ── Colour palette for bounding boxes ───────────────────────────────────────
BOX_COLOURS = [
    "#b081ff", "#ff6b6b", "#4ecdc4", "#ffd93d",
    "#6bcb77", "#4d96ff", "#ff922b", "#f06595",
]

# ── Model options ────────────────────────────────────────────────────────────
MODEL_OPTIONS = {
    "Nano  — fastest":         "yolov8n.pt",
    "Small  — balanced":       "yolov8s.pt",
    "Medium  — most accurate": "yolov8m.pt",
}


# ── Cached model loader ──────────────────────────────────────────────────────
# model_name is the cache key: each size loads and stores separately.
@st.cache_resource
def get_model(model_name):
    return load_model(model_name)


# ── Helper: draw bounding boxes ──────────────────────────────────────────────
def draw_boxes(pil_image, detections, label_to_colour):
    """Returns an annotated copy of pil_image with boxes and labels drawn."""
    img  = pil_image.copy().convert("RGB")
    draw = ImageDraw.Draw(img)
    for d in detections:
        x1, y1, x2, y2 = d["box"]
        colour     = label_to_colour.get(d["label"], "#ffffff")
        label_text = f"{d['label']} {d['confidence']}"
        draw.rectangle([x1, y1, x2, y2], outline=colour, width=3)
        # Filled background strip behind the label text
        draw.rectangle([x1, y1 - 18, x1 + len(label_text) * 8, y1], fill=colour)
        draw.text((x1 + 2, y1 - 17), label_text, fill="black")
    return img


# ── Helper: PIL image → PNG bytes (for download button) ─────────────────────
def image_to_bytes(pil_image):
    """Encodes a PIL Image as PNG bytes that st.download_button can serve."""
    buf = io.BytesIO()
    pil_image.save(buf, format="PNG")
    return buf.getvalue()


# ── Helper: build a CSV report in memory ────────────────────────────────────
def build_csv(filename, summary_dict):
    """
    Returns a UTF-8 CSV string with one row per detected object type.
    Parameters:
        filename     : original image filename, included in the report
        summary_dict : output of summarize_detections()
    """
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["Image", "Object", "Count", "Best confidence"])
    for label, stats in summary_dict.items():
        writer.writerow([filename, label, stats["count"], stats["best_confidence"]])
    return buf.getvalue()


# ════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# Everything inside `with st.sidebar:` appears in the collapsible left panel.
# ════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    # st.logo() pins the image to the very top of the sidebar.
    # It was added in Streamlit 1.36 and is available in our version (1.68).
    # image= accepts a file path string directly.
    st.logo("assets/logo.svg")

    st.markdown("### ⚙️ Settings")

    selected_label = st.selectbox(
        "Model size",
        options=list(MODEL_OPTIONS.keys()),
        index=0,
    )
    selected_model = MODEL_OPTIONS[selected_label]

    min_confidence = st.slider(
        "Minimum confidence",
        min_value=0.0,
        max_value=1.0,
        value=0.40,
        step=0.05,
        help="Only show detections the model is at least this confident about. "
             "Lower = more results; Higher = fewer but more reliable.",
    )

    # Small "About" caption at the bottom of the sidebar
    st.markdown(
        """
        <div class="sidebar-about">
        <strong>SceneSense AI</strong> uses YOLOv8 to detect objects
        in photos. All three model sizes know the same 80 object types
        from the COCO dataset.<br><br>
        Built with Streamlit · Ultralytics · Pillow
        </div>
        """,
        unsafe_allow_html=True,
    )


# ════════════════════════════════════════════════════════════════════════════
# HERO SECTION
# Logo on the left, gradient title + tagline + badges on the right.
# We use an HTML flex-row so they sit side by side and wrap gracefully
# on a narrow screen.
# ════════════════════════════════════════════════════════════════════════════
st.markdown(
    f"""
    <div class="hero-row">
      <!-- Logo: embedded as a data URI so it works without a web server -->
      <img src="{_LOGO_DATA_URI}" class="hero-logo" alt="SceneSense AI logo"/>
      <!-- Title block -->
      <div class="hero-text">
        <p class="hero-title">SceneSense AI</p>
        <p class="hero-tagline">See what's in any scene. Instantly.</p>
        <div class="badge-row">
          <span class="badge">📦 80 object types</span>
          <span class="badge">🔎 Text-guided search</span>
          <span class="badge">🖼️ Multiple images</span>
          <span class="badge">🎬 Video analysis</span>
        </div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ════════════════════════════════════════════════════════════════════════════
# TABS
# st.tabs() returns a list of tab context-managers in the order given.
# Everything indented under `with tab:` appears only on that tab.
# ════════════════════════════════════════════════════════════════════════════
tab_images, tab_video, tab_about = st.tabs(["🖼️ Images", "🎬 Video", "ℹ️ About"])


# ════════════════════════════════════════════════════════════════════════════
# IMAGES TAB
# ════════════════════════════════════════════════════════════════════════════
with tab_images:

    # ── Mode selector ────────────────────────────────────────────────────────
    mode = st.radio(
        "Mode",
        options=["Find Specific Objects", "Detect Everything"],
        horizontal=True,
    )

    # ── Instruction input + example chips ────────────────────────────────────
    # st.session_state is a dictionary that persists across reruns.
    # We use it to let chip buttons pre-fill the text input.
    instruction = ""

    if mode == "Find Specific Objects":

        # Initialise the session_state key on the very first run
        if "instruction" not in st.session_state:
            st.session_state["instruction"] = ""

        # Four example chips displayed as buttons in one row
        CHIPS = [
            "find the person and the laptop",
            "show me the cup",
            "where is the chair",
            "find the plant",
        ]

        st.markdown("**Try an example:**")
        chip_cols = st.columns(len(CHIPS))   # one column per chip
        for col, chip_text in zip(chip_cols, CHIPS):
            with col:
                # When the user clicks this button, store its text in session_state.
                # On the NEXT rerun (triggered by the click) the text_input below
                # will read that value and appear pre-filled.
                if st.button(chip_text, key=f"chip_{chip_text}"):
                    st.session_state["instruction"] = chip_text

        # Text input — its value is kept in sync with session_state["instruction"]
        instruction = st.text_input(
            "What do you want to find?",
            value       = st.session_state["instruction"],
            placeholder = "e.g. find the person and the laptop",
            key         = "instruction_input",
        )
        # Keep session_state in sync when the user types manually
        st.session_state["instruction"] = instruction

    # ── File uploader ─────────────────────────────────────────────────────────
    uploaded_files = st.file_uploader(
        "Upload images",
        type               = ["jpg", "jpeg", "png"],
        accept_multiple_files = True,
        help               = "JPG or PNG. Real photos work best.",
    )
    st.caption("JPG or PNG. Real photos work best.")

    # ── Analyse button ────────────────────────────────────────────────────────
    # Wrap in a div with class "analyse-btn" so style.css can target it
    st.markdown('<div class="analyse-btn">', unsafe_allow_html=True)
    analyse = st.button("🔍 Analyse Images")
    st.markdown('</div>', unsafe_allow_html=True)

    # ════════════════════════════════════════════════════════════════════════
    # MAIN LOGIC  —  runs only when the button is clicked
    # ════════════════════════════════════════════════════════════════════════
    if analyse:

        # ── Guards ───────────────────────────────────────────────────────────
        if not uploaded_files:
            st.warning("Please upload at least one image.")
            st.stop()

        if mode == "Find Specific Objects" and instruction.strip() == "":
            st.warning("Please type an instruction, or click one of the example chips above.")
            st.stop()

        # Parse instruction once (only used in mode 1)
        wanted_labels = []
        if mode == "Find Specific Objects":
            wanted_labels = parse_instruction(instruction)
            if not wanted_labels:
                st.info(
                    "No recognisable object names found in your instruction. "
                    "This app knows 80 common objects — people, animals, furniture, "
                    "vehicles, food, electronics, and more. "
                    "Try something like 'find the cat and the laptop'."
                )
                st.stop()

        # Load the model (from cache after the first run)
        with st.spinner(f"Loading {selected_label} model …"):
            model = get_model(selected_model)

        # Accumulate counts across all images for the final chart
        global_counts = {}

        # ── Progress bar setup ────────────────────────────────────────────────
        # Only show the progress bar when there is more than one image,
        # because a bar that jumps from 0 to 100% instantly is confusing.
        show_progress = len(uploaded_files) > 1
        if show_progress:
            progress_bar  = st.progress(0, text="Analysing images …")

        # ════════════════════════════════════════════════════════════════════
        # LOOP OVER EVERY UPLOADED IMAGE
        # ════════════════════════════════════════════════════════════════════
        for idx, uploaded_file in enumerate(uploaded_files):

            pil_image = Image.open(uploaded_file)

            # ── Detect + filter ───────────────────────────────────────────────
            with st.spinner(f"Analysing {uploaded_file.name} …"):
                all_detections = detect_objects(model, pil_image)

            if mode == "Find Specific Objects":
                display_detections = filter_detections(
                    all_detections, wanted_labels, min_confidence
                )
            else:
                # Keep everything above the confidence threshold
                display_detections = [
                    d for d in all_detections
                    if d["confidence"] >= min_confidence
                ]

            # ── Per-image result card ─────────────────────────────────────────
            # st.expander creates a collapsible section with a title.
            # expanded=True means it starts open.
            with st.expander(f"📄 {uploaded_file.name}", expanded=True):

                # Guard: nothing found in this image
                if not display_detections:
                    if mode == "Find Specific Objects":
                        st.info(
                            f"Looking for: **{', '.join(wanted_labels)}** — "
                            "not found at the current confidence level. "
                            "Try lowering the confidence slider."
                        )
                    else:
                        st.info(
                            "No objects detected at the current confidence level. "
                            "Try lowering the confidence slider."
                        )
                    # Update progress even for empty images, then continue
                    if show_progress:
                        progress_bar.progress(
                            (idx + 1) / len(uploaded_files),
                            text=f"Analysed {idx + 1} / {len(uploaded_files)} images"
                        )
                    continue   # move to the next image

                # ── Assign colours ────────────────────────────────────────────
                if mode == "Find Specific Objects":
                    label_to_colour = {lbl: "#b081ff" for lbl in wanted_labels}
                else:
                    unique_labels   = sorted({d["label"] for d in display_detections})
                    label_to_colour = {
                        lbl: BOX_COLOURS[i % len(BOX_COLOURS)]
                        for i, lbl in enumerate(unique_labels)
                    }

                # ── Draw boxes ────────────────────────────────────────────────
                result_img = draw_boxes(pil_image, display_detections, label_to_colour)

                # ── Side-by-side images ───────────────────────────────────────
                img_col1, img_col2 = st.columns(2)
                with img_col1:
                    st.caption("Original")
                    st.image(pil_image, width='stretch')
                with img_col2:
                    st.caption("Detected")
                    st.image(result_img, width='stretch')

                # ── Summary stats ─────────────────────────────────────────────
                summary         = summarize_detections(display_detections)
                total_objects   = sum(s["count"]           for s in summary.values())
                different_types = len(summary)
                avg_confidence  = round(
                    sum(s["best_confidence"] for s in summary.values()) / different_types, 2
                )

                m1, m2, m3 = st.columns(3)
                m1.metric("Total objects",    total_objects)
                m2.metric("Different types",  different_types)
                m3.metric("Avg confidence",   f"{int(avg_confidence * 100)}%")

                # ── Scene summary callout ─────────────────────────────────────
                summary_text = scene_summary(summary)
                st.markdown(
                    f'<div class="callout">🧠 {summary_text}</div>',
                    unsafe_allow_html=True,
                )

                # ── Object grid ───────────────────────────────────────────────
                # Show result cards in rows of 4.
                COLS_PER_ROW = 4
                labels  = list(summary.keys())
                # Build rows: each row is a slice of `labels`
                rows = [labels[i:i + COLS_PER_ROW] for i in range(0, len(labels), COLS_PER_ROW)]

                for row in rows:
                    grid_cols = st.columns(COLS_PER_ROW)
                    for col, lbl in zip(grid_cols, row):
                        s     = summary[lbl]
                        emoji = LABEL_EMOJI.get(lbl, DEFAULT_EMOJI)
                        conf  = s["best_confidence"]
                        # Build the card HTML
                        col.markdown(
                            f"""
                            <div class="obj-card">
                              <div class="obj-emoji">{emoji}</div>
                              <div class="obj-name">{lbl}</div>
                              <div class="obj-count">× {s['count']}</div>
                              <div class="obj-conf">{int(conf * 100)}%</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        # st.progress expects a float 0.0–1.0
                        col.progress(conf)

                # ── Download buttons ──────────────────────────────────────────
                dl1, dl2 = st.columns(2)

                with dl1:
                    st.download_button(
                        label     = "⬇️ Download annotated image (PNG)",
                        data      = image_to_bytes(result_img),
                        file_name = f"scenesense_{uploaded_file.name.rsplit('.', 1)[0]}.png",
                        mime      = "image/png",
                    )

                with dl2:
                    st.download_button(
                        label     = "⬇️ Download CSV report",
                        data      = build_csv(uploaded_file.name, summary),
                        file_name = f"scenesense_{uploaded_file.name.rsplit('.', 1)[0]}.csv",
                        mime      = "text/csv",
                    )

                # ── Accumulate global counts ──────────────────────────────────
                for lbl, s in summary.items():
                    global_counts[lbl] = global_counts.get(lbl, 0) + s["count"]

            # ── Advance progress bar ──────────────────────────────────────────
            if show_progress:
                progress_bar.progress(
                    (idx + 1) / len(uploaded_files),
                    text=f"Analysed {idx + 1} / {len(uploaded_files)} images"
                )

        # ════════════════════════════════════════════════════════════════════
        # OVERALL BAR CHART  (after all images)
        # ════════════════════════════════════════════════════════════════════
        if global_counts:
            st.markdown("---")
            st.subheader("📊 Overall object counts — all images")
            st.bar_chart(global_counts)


# ════════════════════════════════════════════════════════════════════════════
# VIDEO TAB
# ════════════════════════════════════════════════════════════════════════════
with tab_video:

    # ── Analysis speed options ────────────────────────────────────────────────
    SPEED_OPTIONS = {
        "Fast      (every 2 s)":   2.0,
        "Balanced  (every 1 s)":   1.0,
        "Detailed  (every 0.5 s)": 0.5,
    }

    # Maps the "Box smoothness" label to detect_every_n_frames for rendering
    SMOOTH_OPTIONS = {
        "Fast     (every 10 frames)": 10,
        "Balanced (every 5 frames)":   5,
        "Smooth   (every 3 frames)":   3,
    }

    # ── Mode selector ────────────────────────────────────────────────────────
    vid_mode = st.radio(
        "Video mode",
        options    = ["Detect Everything", "Find Specific Objects"],
        horizontal = True,
        key        = "vid_mode",
    )

    vid_instruction = ""
    if vid_mode == "Find Specific Objects":
        if "vid_instruction" not in st.session_state:
            st.session_state["vid_instruction"] = ""
        vid_instruction = st.text_input(
            "What do you want to find in the video?",
            value       = st.session_state["vid_instruction"],
            placeholder = "e.g. find the person and the car",
            key         = "vid_instruction_input",
        )
        st.session_state["vid_instruction"] = vid_instruction

    # ── Video uploader ────────────────────────────────────────────────────────
    uploaded_video = st.file_uploader(
        "Upload a video",
        type = ["mp4", "mov", "avi"],
        key  = "video_uploader",
    )
    st.caption("Short clips of 10–30 seconds work best.")

    # ── Analysis speed + annotated video options ──────────────────────────────
    col_speed, col_smooth = st.columns(2)
    with col_speed:
        speed_label = st.select_slider(
            "Analysis speed",
            options = list(SPEED_OPTIONS.keys()),
            value   = "Balanced  (every 1 s)",
        )
        every_n_seconds = SPEED_OPTIONS[speed_label]

    with col_smooth:
        smooth_label = st.selectbox(
            "Box smoothness",
            options = list(SMOOTH_OPTIONS.keys()),
            index   = 1,   # default: Balanced
        )
        detect_every_n = SMOOTH_OPTIONS[smooth_label]

    # Checkbox — ON by default.  When ticked, we also render the annotated MP4.
    create_video = st.checkbox("Create annotated video (takes longer)", value=True)

    # Show preview of the uploaded video
    if uploaded_video:
        st.video(uploaded_video)

    # ── Analyse button ────────────────────────────────────────────────────────
    st.markdown('<div class="analyse-btn">', unsafe_allow_html=True)
    analyse_vid = st.button("🎬 Analyse Video")
    st.markdown('</div>', unsafe_allow_html=True)

    # ════════════════════════════════════════════════════════════════════════
    # VIDEO ANALYSIS LOGIC
    # ════════════════════════════════════════════════════════════════════════
    if analyse_vid:

        # ── Guards ───────────────────────────────────────────────────────────
        if not uploaded_video:
            st.warning("Please upload a video file first.")
            st.stop()

        if vid_mode == "Find Specific Objects" and vid_instruction.strip() == "":
            st.warning("Please type an instruction, e.g. 'find the person and the car'.")
            st.stop()

        vid_wanted_labels = None
        if vid_mode == "Find Specific Objects":
            vid_wanted_labels = parse_instruction(vid_instruction)
            if not vid_wanted_labels:
                st.info(
                    "No recognisable object names found. "
                    "This app knows 80 common objects. "
                    "Try something like 'find the person and the car'."
                )
                st.stop()

        # Save to temp file so OpenCV can open it
        tmp_path = save_upload_to_temp(uploaded_video)

        info = get_video_info(tmp_path)
        if info is None:
            st.error("Could not open this video. Please try a different file (MP4 works best).")
            os.remove(tmp_path)
            st.stop()

        duration = info["duration"]
        if duration > 30:
            st.info(f"This video is {duration:.1f} s long. Only the first 30 seconds will be analysed.")

        with st.spinner(f"Loading {selected_label} model …"):
            model = get_model(selected_model)

        # ── Step 1: fast frame-sampling analysis ──────────────────────────────
        st.markdown("**Step 1 of 2 — Sampling frames …**")
        prog1     = st.progress(0, text="Sampling …")
        stat1     = st.empty()

        def cb1(f):
            prog1.progress(f, text=f"Sampling … {int(f*100)}%")
            stat1.caption(f"Sampled {int(f*100)}% of frames")

        results = analyse_video(
            model             = model,
            path              = tmp_path,
            every_n_seconds   = every_n_seconds,
            min_confidence    = min_confidence,
            max_seconds       = 30,
            wanted_labels     = vid_wanted_labels,
            progress_callback = cb1,
        )
        prog1.empty(); stat1.empty()

        records    = results["records"]
        key_frames = results["key_frames"]

        if not records:
            os.remove(tmp_path)
            st.info(
                "No objects detected at the current settings. "
                "Try lowering confidence or switching to Detect Everything."
            )
            st.stop()

        # ── Step 2 (optional): render the annotated video ─────────────────────
        annotated_path = None   # will be set if rendering succeeds

        if create_video:
            st.markdown("**Step 2 of 2 — Rendering annotated video …**")
            prog2 = st.progress(0, text="Rendering …")
            stat2 = st.empty()

            def cb2(f):
                prog2.progress(f, text=f"Rendering … {int(f*100)}%")
                stat2.caption(f"Encoded {int(f*100)}% of frames")

            # Create a second temp file for the output MP4
            import tempfile as _tf
            out_tmp = _tf.NamedTemporaryFile(
                suffix=".mp4", prefix="scenesense_out_", delete=False
            )
            out_tmp.close()
            out_path = out_tmp.name

            try:
                render_annotated_video(
                    model                 = model,
                    input_path            = tmp_path,
                    output_path           = out_path,
                    min_confidence        = min_confidence,
                    detect_every_n_frames = detect_every_n,
                    wanted_labels         = vid_wanted_labels,
                    max_seconds           = 30,
                    progress_callback     = cb2,
                )
                annotated_path = out_path
            except Exception as e:
                # Rendering failed — warn the user but continue showing results
                st.warning(
                    f"Annotated video could not be created ({e}). "
                    "Showing frame-by-frame viewer instead."
                )
                try:
                    os.remove(out_path)
                except OSError:
                    pass
            finally:
                prog2.empty(); stat2.empty()

        # Clean up the input temp file — we're done reading it
        try:
            os.remove(tmp_path)
        except OSError:
            pass

        # ── Video display: original | annotated ──────────────────────────────
        if annotated_path:
            vid_col1, vid_col2 = st.columns(2)
            with vid_col1:
                st.caption("🎥 Original video")
                # Re-read uploaded_video bytes for st.video
                uploaded_video.seek(0)
                st.video(uploaded_video.read())
            with vid_col2:
                st.caption("🎯 Detected video")
                # Read the annotated MP4 bytes into memory for st.video,
                # then delete the temp file from disk.
                with open(annotated_path, "rb") as f:
                    ann_bytes = f.read()
                st.video(ann_bytes)
                st.download_button(
                    label     = "⬇️ Download annotated MP4",
                    data      = ann_bytes,
                    file_name = f"scenesense_{uploaded_video.name.rsplit('.', 1)[0]}_annotated.mp4",
                    mime      = "video/mp4",
                )
            try:
                os.remove(annotated_path)
            except OSError:
                pass

        # ── Summary metrics ───────────────────────────────────────────────────
        vid_summary   = summarize_video(records)
        total_sampled = max(len(records), int(min(duration, 30) / every_n_seconds) + 1)
        diff_types    = len(vid_summary)

        st.markdown("---")
        vm1, vm2, vm3 = st.columns(3)
        vm1.metric("Duration",           f"{min(duration, 30):.1f} s")
        vm2.metric("Frames analysed",    f"{total_sampled}")
        vm3.metric("Object types found", diff_types)

        # Scene summary callout using peak counts
        peak_dict = {
            lbl: {"count": s["peak_count"], "best_confidence": 1.0}
            for lbl, s in vid_summary.items()
        }
        video_sentence = scene_summary(peak_dict).replace(
            "I can see", "Across this clip I saw up to", 1
        )
        st.markdown(
            f'<div class="callout">🎬 {video_sentence}</div>',
            unsafe_allow_html=True,
        )

        # ── Object result cards ───────────────────────────────────────────────
        st.markdown("#### Objects detected")
        COLS_PER_ROW = 4
        v_labels = list(vid_summary.keys())
        v_rows   = [v_labels[i:i + COLS_PER_ROW] for i in range(0, len(v_labels), COLS_PER_ROW)]

        for row in v_rows:
            gcols = st.columns(COLS_PER_ROW)
            for col, lbl in zip(gcols, row):
                s     = vid_summary[lbl]
                emoji = LABEL_EMOJI.get(lbl, DEFAULT_EMOJI)
                col.markdown(
                    f"""
                    <div class="obj-card">
                      <div class="obj-emoji">{emoji}</div>
                      <div class="obj-name">{lbl}</div>
                      <div class="obj-peak">peak: {s['peak_count']}</div>
                      <div class="obj-seen">{s['first_seen']:.1f}s – {s['last_seen']:.1f}s</div>
                      <div class="obj-count">in {s['frames_present']} frame(s)</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        # ── Timeline chart (fixed) ────────────────────────────────────────────
        # Build a pandas DataFrame with time (seconds) as the index and one
        # column per object type.  Altair uses this to draw a labelled line
        # chart with a colour legend.

        all_times = sorted({r["time"] for r in records})

        # timeline_dict: { label -> {time -> count} }
        # We use a dict of dicts first so we can fill missing times with 0.
        timeline_dict = {lbl: {} for lbl in vid_summary}
        for r in records:
            for lbl in vid_summary:
                timeline_dict[lbl][r["time"]] = r["counts"].get(lbl, 0)

        # Build rows: one row per timestamp, one column per label
        df_rows = []
        for t in all_times:
            row_data = {"time_s": t}
            for lbl in vid_summary:
                row_data[lbl] = timeline_dict[lbl].get(t, 0)
            df_rows.append(row_data)

        df = pd.DataFrame(df_rows)   # DataFrame with columns: time_s, label1, label2, …

        # Altair needs the data in "long" format: one row per (time, label, count).
        # pd.melt() reshapes from wide to long.
        # id_vars="time_s"       : keep this column as-is
        # var_name="Object"      : new column holding the label name
        # value_name="Count"     : new column holding the count value
        df_long = df.melt(id_vars="time_s", var_name="Object", value_name="Count")

        st.markdown("#### 📈 Object counts over time (seconds)")

        chart = (
            alt.Chart(df_long)
            .mark_line(point=True)           # draw lines with dots at each data point
            .encode(
                x   = alt.X("time_s:Q", title="Time (seconds)"),
                y   = alt.Y("Count:Q",  title="Object count"),
                color = alt.Color("Object:N", legend=alt.Legend(title="Object")),
                tooltip = ["time_s", "Object", "Count"],
            )
            .properties(title="Object counts over time", height=300)
        )

        st.altair_chart(chart, use_container_width=True)

        # ── Frame-by-frame viewer ─────────────────────────────────────────────
        # Works even if the annotated video rendering failed.
        # Shows the original sampled frame alongside the frame with drawn boxes.
        with st.expander("🔍 Frame-by-frame viewer", expanded=False):
            if not key_frames:
                st.info("No frames available to display.")
            else:
                # Slider lets the user step through the available key frames.
                # The slider value is an index (0, 1, 2, 3).
                frame_idx = st.slider(
                    "Frame",
                    min_value = 0,
                    max_value = len(key_frames) - 1,
                    value     = 0,
                    format    = "Frame %d",
                    key       = "frame_slider",
                )
                kf = key_frames[frame_idx]

                # Find the detection record closest to this frame's timestamp
                # so we can draw boxes on the original frame for the right panel.
                matching_record = None
                for r in records:
                    if abs(r["time"] - kf["time"]) < (every_n_seconds / 2):
                        matching_record = r
                        break

                # Build a colour map for labels seen in this frame
                frame_labels  = list(matching_record["counts"].keys()) if matching_record else []
                frame_colours = {
                    lbl: BOX_COLOURS[i % len(BOX_COLOURS)]
                    for i, lbl in enumerate(frame_labels)
                }

                # Reconstruct a minimal detections list from the record counts
                # (we don't have box coordinates here, so we show the original
                #  frame on the left and the annotated key-frame on the right)
                fv_col1, fv_col2 = st.columns(2)
                with fv_col1:
                    st.caption(f"Original  —  t = {kf['time']:.1f} s")
                    st.image(kf["image"], width='stretch')
                with fv_col2:
                    st.caption(f"Detections  —  t = {kf['time']:.1f} s")
                    # Find the annotated key-frame from results if boxes were drawn.
                    # key_frames only has the raw PIL frame; for the detected view
                    # we re-run detection on this single frame (fast, one frame only).
                    with st.spinner("Detecting …"):
                        single_dets = detect_objects(model, kf["image"])
                        if vid_wanted_labels:
                            single_dets = [
                                d for d in single_dets
                                if d["label"] in vid_wanted_labels
                                and d["confidence"] >= min_confidence
                            ]
                        else:
                            single_dets = [
                                d for d in single_dets
                                if d["confidence"] >= min_confidence
                            ]
                    unique_lbl   = sorted({d["label"] for d in single_dets})
                    det_colours  = {
                        lbl: BOX_COLOURS[i % len(BOX_COLOURS)]
                        for i, lbl in enumerate(unique_lbl)
                    }
                    annotated_kf = draw_boxes(kf["image"], single_dets, det_colours)
                    st.image(annotated_kf, width='stretch')

                st.caption(
                    f"Showing frame {frame_idx + 1} of {len(key_frames)}  —  "
                    f"t = {kf['time']:.1f} s"
                )

        # ── CSV download ──────────────────────────────────────────────────────
        csv_buf = io.StringIO()
        w = csv.writer(csv_buf)
        w.writerow(["Time (s)"] + sorted(vid_summary.keys()))
        for r in sorted(records, key=lambda x: x["time"]):
            w.writerow(
                [r["time"]] + [r["counts"].get(lbl, 0) for lbl in sorted(vid_summary.keys())]
            )

        st.download_button(
            label     = "⬇️ Download timeline CSV",
            data      = csv_buf.getvalue(),
            file_name = f"scenesense_video_{uploaded_video.name.rsplit('.', 1)[0]}.csv",
            mime      = "text/csv",
        )


# ════════════════════════════════════════════════════════════════════════════
# ABOUT TAB
# ════════════════════════════════════════════════════════════════════════════
with tab_about:
    st.markdown(
        """
        <div class="about-card">
          <h3>What is SceneSense AI?</h3>
          <p>SceneSense AI lets you upload any photo and either search for
          specific objects by typing a plain-English instruction, or scan the
          whole scene to discover everything in it.</p>

          <h3>How does it work?</h3>
          <ul>
            <li><strong>NLP parser</strong> — reads your instruction and
                extracts object names, handling synonyms (e.g. "mobile" →
                "cell phone") and simple plurals.</li>
            <li><strong>YOLOv8 detector</strong> — a pretrained neural
                network that recognises 80 everyday object types from the
                COCO dataset, returning a bounding box and confidence score
                for each detection.</li>
            <li><strong>Filter</strong> — keeps only the detections matching
                your request and above your chosen confidence threshold.</li>
          </ul>

          <h3>The 80 object types</h3>
          <p>People · animals (cat, dog, horse, elephant…) · vehicles
          (car, bus, bicycle…) · furniture (chair, couch, bed…) ·
          electronics (laptop, phone, TV…) · kitchen items (cup, fork,
          bottle…) · food (banana, pizza, donut…) · sports equipment ·
          and more.</p>

          <h3>Tips</h3>
          <ul>
            <li>Use clear, well-lit photos for best results.</li>
            <li>Lower the confidence slider to catch more objects;
                raise it to reduce false detections.</li>
            <li>Switch to the Medium model for harder images.</li>
          </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
