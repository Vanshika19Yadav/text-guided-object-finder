# video_utils.py
# Helpers for video analysis in SceneSense AI.
# Uses OpenCV (cv2) to read video frames and the existing detect_objects()
# from detector.py to run detection on each sampled frame.
# No new pip installs needed — cv2 ships with ultralytics.

import os
import tempfile

import cv2                          # OpenCV: reads video files frame by frame
from PIL import Image               # converts raw pixel data into a PIL Image

from detector import detect_objects, filter_detections


# ── 1. SAVE UPLOAD TO TEMP FILE ──────────────────────────────────────────────
def save_upload_to_temp(uploaded_file):
    """
    Writes a Streamlit UploadedFile object to a real file on disk and returns
    the file path.

    WHY: OpenCV's VideoCapture only accepts a file path string.  Streamlit
    gives us an in-memory file object, so we must write it to disk first.

    Parameters:
        uploaded_file : the object returned by st.file_uploader()

    Returns:
        A string — the full path to the temporary file, e.g.
        "C:/Users/.../AppData/Local/Temp/scenesense_abc123.mp4"
    """
    # Get the original file extension (e.g. ".mp4") so OpenCV knows the format
    suffix = os.path.splitext(uploaded_file.name)[1]   # splitext("clip.mp4") -> ("clip", ".mp4")

    # tempfile.NamedTemporaryFile creates a file in the OS temp folder.
    # delete=False means the file stays on disk after we close it;
    # we delete it ourselves later once analysis is done.
    tmp = tempfile.NamedTemporaryFile(
        suffix  = suffix,
        prefix  = "scenesense_",
        delete  = False,
    )

    # Write the uploaded bytes to the temp file, then close it
    tmp.write(uploaded_file.read())
    tmp.close()

    return tmp.name   # return the path string


# ── 2. GET VIDEO INFO ─────────────────────────────────────────────────────────
def get_video_info(path):
    """
    Opens a video file and reads its basic properties without decoding frames.

    Parameters:
        path : file path string returned by save_upload_to_temp()

    Returns:
        A dict:
        {
            "fps"          : frames per second (float), e.g. 29.97
            "total_frames" : total number of frames (int)
            "duration"     : length in seconds (float), e.g. 12.4
        }
        Returns None if the file cannot be opened.
    """
    cap = cv2.VideoCapture(path)      # open the file; no frames are decoded yet

    if not cap.isOpened():
        cap.release()
        return None

    fps          = cap.get(cv2.CAP_PROP_FPS)           # frames per second
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration     = total_frames / fps if fps > 0 else 0.0

    cap.release()   # close the file — we only needed the metadata
    return {
        "fps":          fps,
        "total_frames": total_frames,
        "duration":     round(duration, 2),
    }


# ── 3. ANALYSE VIDEO ──────────────────────────────────────────────────────────
def analyse_video(
    model,
    path,
    every_n_seconds,
    min_confidence,
    max_seconds       = 30,
    wanted_labels     = None,
    progress_callback = None,
):
    """
    Samples one frame every `every_n_seconds` up to `max_seconds` and runs
    object detection on each sampled frame.

    Parameters:
        model            : YOLO model from load_model()
        path             : path to the video file (string)
        every_n_seconds  : gap between sampled frames (float), e.g. 1.0
        min_confidence   : only keep detections at or above this score
        max_seconds      : hard cap — analyse at most this many seconds (default 30)
        wanted_labels    : list of COCO label strings to keep; None = keep all
        progress_callback: optional function(fraction: float) called after each
                           sampled frame so the caller can update a progress bar

    Returns:
        {
            "records":    list of {"time": float, "counts": {label: int}}
                          one entry per sampled frame that had at least one detection
            "key_frames": list of up to 4 dicts {"time": float, "image": PIL Image}
                          the frames chosen to represent the clip visually
        }
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        cap.release()
        return {"records": [], "key_frames": []}

    fps          = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration     = total_frames / fps if fps > 0 else 0.0

    # Clamp to max_seconds
    analyse_up_to = min(duration, max_seconds)

    # Build the list of timestamps (in seconds) we want to sample
    # e.g. every_n_seconds=1.0 -> [0.0, 1.0, 2.0, ... up to analyse_up_to]
    sample_times = []
    t = 0.0
    while t <= analyse_up_to:
        sample_times.append(round(t, 3))
        t += every_n_seconds

    total_samples = len(sample_times)

    records    = []   # one dict per sampled frame that had detections
    all_frames = []   # stores (time, pil_image, detection_count) for key-frame selection

    for i, timestamp in enumerate(sample_times):

        # Jump to the exact frame for this timestamp.
        # cv2.CAP_PROP_POS_MSEC sets the playhead in milliseconds.
        cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)

        # Read one frame.  `ret` is True if a frame was returned; `frame` is
        # a NumPy array of shape (height, width, 3) with BGR colour channels.
        ret, frame = cap.read()

        if not ret:
            # Could not read this frame (e.g. end of file) — skip it
            if progress_callback:
                progress_callback((i + 1) / total_samples)
            continue

        # ── BGR → RGB → PIL Image ──────────────────────────────────────────
        # OpenCV stores colour as Blue-Green-Red (BGR).
        # PIL and YOLO both expect Red-Green-Blue (RGB).
        # cv2.cvtColor(..., cv2.COLOR_BGR2RGB) swaps the channel order.
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_frame = Image.fromarray(rgb_frame)   # fromarray wraps the NumPy array as a PIL Image

        # ── Detect objects in this frame ───────────────────────────────────
        detections = detect_objects(model, pil_frame)

        # ── Filter by confidence (and by wanted_labels if given) ───────────
        if wanted_labels:
            detections = filter_detections(detections, wanted_labels, min_confidence)
        else:
            detections = [d for d in detections if d["confidence"] >= min_confidence]

        # Count how many times each label appears in this frame
        counts = {}
        for d in detections:
            counts[d["label"]] = counts.get(d["label"], 0) + 1

        if counts:   # only record frames that had at least one detection
            records.append({"time": timestamp, "counts": counts})

        # Store frame info for key-frame selection (even empty frames are stored
        # so we have something to show if no detections are found)
        all_frames.append({
            "time":  timestamp,
            "image": pil_frame,
            "n":     len(detections),   # number of detections in this frame
        })

        # Report progress
        if progress_callback:
            progress_callback((i + 1) / total_samples)

    cap.release()   # always close the video file, even if something went wrong

    # ── Select up to 4 key frames ──────────────────────────────────────────
    # Strategy: always include the frame with the most detections, then fill
    # the remaining slots with evenly-spaced frames from the rest.
    key_frames = _select_key_frames(all_frames, n=4)

    return {"records": records, "key_frames": key_frames}


def _select_key_frames(all_frames, n=4):
    """
    Chooses up to n representative frames from the full list.
    Always includes the busiest frame (most detections).
    Remaining slots are filled with evenly-spaced frames.

    Returns a list of dicts: [{"time": float, "image": PIL Image}, ...]
    """
    if not all_frames:
        return []

    if len(all_frames) <= n:
        # Fewer frames than slots — return all of them
        return [{"time": f["time"], "image": f["image"]} for f in all_frames]

    # Find the index of the frame with the highest detection count
    busiest_idx = max(range(len(all_frames)), key=lambda i: all_frames[i]["n"])

    # Build evenly-spaced indices across the full list, excluding the busiest
    remaining_indices = [i for i in range(len(all_frames)) if i != busiest_idx]
    slots             = n - 1   # one slot already taken by the busiest frame

    # linspace gives `slots` evenly-spaced positions from 0 to len-1
    if slots > 0 and remaining_indices:
        step       = max(1, len(remaining_indices) // slots)
        spaced_idx = [remaining_indices[j] for j in range(0, len(remaining_indices), step)][:slots]
    else:
        spaced_idx = []

    chosen_indices = sorted(set([busiest_idx] + spaced_idx))

    return [
        {"time": all_frames[i]["time"], "image": all_frames[i]["image"]}
        for i in chosen_indices
    ]


# ── 4. SUMMARIZE VIDEO ────────────────────────────────────────────────────────
def summarize_video(records):
    """
    Aggregates per-frame detection records into a per-object-type summary.

    Parameters:
        records : the "records" list returned by analyse_video()
                  each entry is {"time": float, "counts": {label: int}}

    Returns:
        A dict keyed by label:
        {
            "cat": {
                "peak_count":    2,      # max seen in any single frame
                "first_seen":    1.0,    # earliest timestamp (seconds)
                "last_seen":    18.0,    # latest timestamp (seconds)
                "frames_present": 7,     # how many sampled frames it appeared in
            },
            ...
        }
    """
    summary = {}

    for record in records:
        t      = record["time"]
        counts = record["counts"]   # {label: count} for this frame

        for label, count in counts.items():
            if label not in summary:
                summary[label] = {
                    "peak_count":     0,
                    "first_seen":     t,
                    "last_seen":      t,
                    "frames_present": 0,
                }

            s = summary[label]
            s["peak_count"]     = max(s["peak_count"], count)   # keep the highest count
            s["first_seen"]     = min(s["first_seen"],  t)       # earliest timestamp
            s["last_seen"]      = max(s["last_seen"],   t)       # latest timestamp
            s["frames_present"] += 1                             # count this frame

    return summary


# ── 5. RENDER ANNOTATED VIDEO ─────────────────────────────────────────────────

# Colour palette — same as app.py's BOX_COLOURS so the video matches the UI.
# Each unique label gets a consistent colour assigned on first appearance.
_BOX_COLOURS = [
    "#b081ff", "#ff6b6b", "#4ecdc4", "#ffd93d",
    "#6bcb77", "#4d96ff", "#ff922b", "#f06595",
]


def _hex_to_rgb(hex_colour):
    """
    Converts a CSS hex colour string like "#b081ff" to an (R, G, B) tuple.
    Used when drawing with Pillow, which uses RGB tuples for colours.
    """
    h = hex_colour.lstrip("#")          # remove the leading '#'
    return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))   # parse pairs of hex digits


def _make_even(value):
    """
    Returns `value` rounded DOWN to the nearest even integer.
    H.264 (yuv420p) requires both width and height to be even numbers.
    If they are odd, the encoder raises an error.
    """
    return value if value % 2 == 0 else value - 1


def render_annotated_video(
    model,
    input_path,
    output_path,
    min_confidence,
    detect_every_n_frames = 5,
    wanted_labels         = None,
    max_seconds           = 30,
    max_width             = 720,
    progress_callback     = None,
):
    """
    Reads a video frame by frame, runs detection every N frames, draws
    bounding boxes on EVERY frame (using the most recent detections for
    frames in between), and writes the result as an H.264 MP4.

    Parameters:
        model                 : YOLO model from load_model()
        input_path            : path to the source video file (string)
        output_path           : where to write the annotated MP4 (string)
        min_confidence        : only keep detections at or above this score
        detect_every_n_frames : run the detector on 1 out of every N frames.
                                On other frames, the most recent boxes are
                                redrawn — this is called "box persistence".
        wanted_labels         : list of COCO labels to keep; None = keep all
        max_seconds           : hard cap — stop processing after this many seconds
        max_width             : resize frames so width <= max_width (keeps aspect ratio)
        progress_callback     : optional function(fraction: float) called each frame

    Returns:
        output_path (the same string passed in), so the caller knows where
        the file ended up.

    Raises:
        RuntimeError if the input video cannot be opened.
    """
    import imageio                      # write the video file
    import imageio_ffmpeg               # provides the libx264 encoder to imageio
    from PIL import ImageDraw           # draw rectangles and text on PIL images
    import numpy as np                  # convert PIL Image back to a NumPy array for imageio

    # ── Open the source video ─────────────────────────────────────────────────
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {input_path}")

    fps          = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration     = total_frames / fps if fps > 0 else 0.0

    # How many frames to process (capped at max_seconds)
    frames_to_process = min(total_frames, int(max_seconds * fps))

    # ── Calculate output dimensions ───────────────────────────────────────────
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Scale down if the video is wider than max_width, keeping aspect ratio
    if orig_w > max_width:
        scale   = max_width / orig_w    # e.g. 720/1280 = 0.5625
        out_w   = max_width
        out_h   = int(orig_h * scale)
    else:
        out_w   = orig_w
        out_h   = orig_h

    # H.264 / yuv420p requires EVEN width and height — round down if needed
    out_w = _make_even(out_w)
    out_h = _make_even(out_h)

    # ── Assign colours to labels (consistent across the whole video) ──────────
    # We build this dict as new labels appear during processing.
    label_colour_map = {}   # { "person": (176, 129, 255), "car": (255, 107, 107), ... }
    colour_index     = 0    # cycles through _BOX_COLOURS

    # ── Open imageio writer ───────────────────────────────────────────────────
    # imageio.get_writer() opens an ffmpeg subprocess that receives raw RGB
    # frames one at a time and encodes them into an MP4 file.
    # codec="libx264"  : H.264 — the format browsers support natively
    # pixelformat="yuv420p" : required for compatibility with most players
    # fps=fps          : match the original video's frame rate
    writer = imageio.get_writer(
        output_path,
        fps         = fps,
        codec       = "libx264",
        pixelformat = "yuv420p",
        output_params = ["-crf", "23"],   # crf=23 is a good quality/size balance
    )

    # ── State: most-recently-detected boxes ───────────────────────────────────
    # On frames where we don't run detection, we redraw these boxes instead.
    # This is "box persistence" — boxes stay on screen until the next detection.
    latest_detections = []

    try:
        for frame_idx in range(frames_to_process):

            # Read the next frame sequentially
            ret, bgr_frame = cap.read()
            if not ret:
                break   # end of file reached earlier than expected

            # ── Convert BGR → RGB ─────────────────────────────────────────────
            # OpenCV gives us BGR; Pillow and imageio need RGB.
            rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)

            # ── Resize to output dimensions ───────────────────────────────────
            # cv2.resize(src, (width, height)) — note: width before height here
            if (orig_w, orig_h) != (out_w, out_h):
                rgb_frame = cv2.resize(rgb_frame, (out_w, out_h),
                                       interpolation=cv2.INTER_AREA)
                # INTER_AREA is best for shrinking; avoids aliasing artefacts

            # ── Run detection every Nth frame ─────────────────────────────────
            # frame_idx % detect_every_n_frames == 0  means "this is the Nth frame"
            if frame_idx % detect_every_n_frames == 0:

                pil_frame = Image.fromarray(rgb_frame)   # PIL Image for YOLO
                raw_dets  = detect_objects(model, pil_frame)

                # Filter by confidence and by wanted_labels (if given)
                if wanted_labels:
                    latest_detections = filter_detections(
                        raw_dets, wanted_labels, min_confidence
                    )
                else:
                    latest_detections = [
                        d for d in raw_dets if d["confidence"] >= min_confidence
                    ]

                # Assign a consistent colour to any new labels we just saw
                for d in latest_detections:
                    lbl = d["label"]
                    if lbl not in label_colour_map:
                        label_colour_map[lbl] = _hex_to_rgb(
                            _BOX_COLOURS[colour_index % len(_BOX_COLOURS)]
                        )
                        colour_index += 1

            # ── Draw the most recent boxes on this frame ──────────────────────
            # (latest_detections may be from this frame or a few frames ago)
            pil_out  = Image.fromarray(rgb_frame)
            draw     = ImageDraw.Draw(pil_out)

            for d in latest_detections:
                x1, y1, x2, y2 = d["box"]

                # Clamp box coordinates to the resized frame dimensions
                # (boxes were computed on the original size; after resizing
                #  they may be slightly off — clamp prevents drawing outside)
                scale_x = out_w / orig_w
                scale_y = out_h / orig_h
                x1 = int(x1 * scale_x); y1 = int(y1 * scale_y)
                x2 = int(x2 * scale_x); y2 = int(y2 * scale_y)

                colour     = label_colour_map.get(d["label"], (255, 255, 255))
                label_text = f"{d['label']} {int(d['confidence']*100)}%"

                # Draw the rectangle border
                draw.rectangle([x1, y1, x2, y2], outline=colour, width=2)

                # Draw a filled label background strip
                text_w = len(label_text) * 7   # rough pixel width estimate
                draw.rectangle([x1, y1 - 16, x1 + text_w, y1], fill=colour)
                draw.text((x1 + 2, y1 - 15), label_text, fill=(0, 0, 0))

            # ── Convert PIL Image back to NumPy array for imageio ─────────────
            # imageio expects a NumPy uint8 array of shape (H, W, 3).
            out_frame = np.array(pil_out)

            # ── Write frame to the video file ─────────────────────────────────
            writer.append_data(out_frame)

            # ── Report progress ───────────────────────────────────────────────
            if progress_callback:
                progress_callback((frame_idx + 1) / frames_to_process)

    finally:
        # Always close both the reader and the writer, even if an error occurred.
        # If the writer is not closed, the MP4 file is incomplete and unplayable.
        cap.release()
        writer.close()

    return output_path
