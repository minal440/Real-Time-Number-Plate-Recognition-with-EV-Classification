"""
ANPR pipeline: YOLOv8 plate detection -> OpenCV preprocessing -> dual-pass EasyOCR
-> HSV EV classification -> entry/exit CSV logging.

Follows the method described in the ANPR IEEE paper.

Usage:
    python anpr.py --source webcam --weights best.pt --display
    python anpr.py --source car.jpg --weights best.pt
    python anpr.py --source parking.mp4 --weights best.pt
"""
import argparse
import csv
import os
import re
import time
from datetime import datetime

import cv2
import easyocr
import numpy as np
from ultralytics import YOLO

LOG_FILE = "plate_log.csv"

# ---------------------------------------------------------------------------
# Stage 3: OCR preprocessing (paper section IV-B)
# ---------------------------------------------------------------------------
SHARPEN_KERNEL = np.array([[0, -1, 0],
                           [-1, 5, -1],
                           [0, -1, 0]])


def preprocess_plate(crop):
    """Resize -> grayscale -> bilateral filter -> sharpen -> adaptive threshold."""
    # 1) Resize to a fixed size so characters are ~70-80 px tall (good for EasyOCR)
    crop = cv2.resize(crop, (300, 100), interpolation=cv2.INTER_LINEAR)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    # 2) Bilateral filter: removes noise but keeps character edges sharp
    filtered = cv2.bilateralFilter(gray, d=11, sigmaColor=17, sigmaSpace=17)
    # Sharpening kernel boosts edges (centre pixel x5 minus its 4 neighbours)
    sharpened = cv2.filter2D(filtered, -1, SHARPEN_KERNEL)

    # 3) Adaptive Gaussian threshold: a local threshold per 11x11 block,
    #    so shadows / uneven light don't ruin the binarisation (Otsu would)
    binary = cv2.adaptiveThreshold(sharpened, 255,
                                   cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 11, 2)
    return binary


# ---------------------------------------------------------------------------
# Stage 4: dual-pass OCR with confidence-based selection (paper section IV-C)
# ---------------------------------------------------------------------------
# Indian plate formats: state(2 letters) district(1-2 digits) series(0-3 letters) number(4 digits),
# e.g. MH12AB1234, DL3CDE5836, and the Bharat series, e.g. 22BH1234AB
PLATE_PATTERNS = [re.compile(r"^[A-Z]{2}[0-9]{1,2}[A-Z]{0,3}[0-9]{4}$"),
                  re.compile(r"^[0-9]{2}BH[0-9]{4}[A-Z]{1,2}$")]
TO_LETTER = {"0": "O", "1": "I", "2": "Z", "5": "S", "6": "G", "8": "B"}
TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "G": "6", "B": "8"}


def clean_text(text):
    """Uppercase and keep only A-Z and 0-9."""
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def is_valid_plate(text):
    return any(p.match(text) for p in PLATE_PATTERNS)


def fix_plate_format(text):
    """Fix common OCR swaps (0/O, 8/B, 5/S...) using the position rules of Indian plates.

    If the text already matches a valid format it is returned unchanged.
    Otherwise: first 2 chars must be letters, next 2 digits, last 4 digits,
    and anything in between letters.
    """
    if is_valid_plate(text) or not 8 <= len(text) <= 11:
        return text
    chars = list(text)
    for i, c in enumerate(chars):
        if i < 2 or 4 <= i < len(chars) - 4:
            chars[i] = TO_LETTER.get(c, c)
        else:
            chars[i] = TO_DIGIT.get(c, c)
    fixed = "".join(chars)
    return fixed if is_valid_plate(fixed) else text


def join_segments(results, height):
    """EasyOCR returns one result per text segment (e.g. "DL" and "3CDE5836",
    or two lines on a square plate). Join them in reading order:
    top line first, then left to right."""
    if not results:
        return "", 0.0
    items = []
    for bbox, text, conf in results:
        ys = [pt[1] for pt in bbox]
        xs = [pt[0] for pt in bbox]
        items.append(((min(ys) + max(ys)) / 2, min(xs), text, conf))
    items.sort()
    lines, current = [], [items[0]]
    for it in items[1:]:
        if it[0] - current[-1][0] > height * 0.25:   # big vertical jump -> new line
            lines.append(current)
            current = [it]
        else:
            current.append(it)
    lines.append(current)
    text = "".join(t for line in lines for _, _, t, _ in sorted(line, key=lambda i: i[1]))
    conf = sum(i[3] for i in items) / len(items)
    return clean_text(text), conf


def read_plate(reader, crop):
    """Run EasyOCR on the raw crop AND the preprocessed crop; keep the best read.

    Returns (text, confidence, valid_format) or (None, 0.0, False).
    A read in valid Indian plate format beats an invalid one; ties go to confidence.
    """
    candidates = []
    for image in (crop, preprocess_plate(crop)):
        text, conf = join_segments(reader.readtext(image), image.shape[0])
        text = fix_plate_format(text)
        # Filters from the paper: at least 6 characters, confidence at least 0.30
        if len(text) >= 6 and conf >= 0.30:
            candidates.append((is_valid_plate(text), conf, text))
    if not candidates:
        return None, 0.0, False
    valid, conf, text = max(candidates)
    return text, conf, valid


# ---------------------------------------------------------------------------
# Stage 5a: EV classification by green-plate colour (paper section IV-D)
# ---------------------------------------------------------------------------
def is_ev_plate(crop, ratio_threshold=0.08):
    """Indian EV plates are green. Measure the share of green pixels in HSV.

    Returns (is_ev, green_ratio). The ratio is shown on screen so the
    threshold can be tuned for a given camera.
    """
    crop = cv2.resize(crop, (200, 80))
    h, w = crop.shape[:2]
    # Centre-crop to 60% x 60% to ignore green car paint / background
    y1, y2 = int(h * 0.2), int(h * 0.8)
    x1, x2 = int(w * 0.2), int(w * 0.8)
    centre = crop[y1:y2, x1:x2]

    hsv = cv2.cvtColor(centre, cv2.COLOR_BGR2HSV)
    lower = np.array([25, 30, 30])     # H, S, V lower bounds
    upper = np.array([100, 255, 255])  # H, S, V upper bounds
    mask = cv2.inRange(hsv, lower, upper)

    green_ratio = cv2.countNonZero(mask) / mask.size
    return green_ratio > ratio_threshold, green_ratio


# ---------------------------------------------------------------------------
# Stage 5b: simple IoU tracker + voting + entry/exit logging (paper section IV-E)
# ---------------------------------------------------------------------------
# Why a tracker: single frames are unreliable. OCR may read half a plate or swap
# D for 0, and glare can hide the green colour of an EV plate. So each plate box
# is followed across frames (matched by IoU overlap, like a minimal SORT tracker),
# and the plate text and EV status are decided by voting over all of its frames.
TRACK_IOU = 0.3          # box overlap needed to say "same plate as last frame"
TRACK_TIMEOUT = 2.0      # seconds without a match before a track is dropped
CONFIRM_VOTES = 3        # a valid-format text must win this many votes to confirm
CONFIRM_VOTES_INVALID = 6  # non-standard plates (e.g. foreign) need more votes
COOLDOWN_SECONDS = 10    # plate must be out of view this long before "exit" is logged

tracks = {}              # track_id -> {"box", "last_seen", "ev_votes", "texts", "plate", "conf"}
vehicle_db = {}          # plate -> {"entry", "exit", "ev", "last_seen"}
_next_track_id = 0


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def edit_distance(a, b):
    """Levenshtein distance: minimum single-character edits to turn a into b."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def match_track(box, now_s):
    """Return the id of the track this box belongs to, creating one if needed."""
    global _next_track_id
    for tid in [t for t, tr in tracks.items() if now_s - tr["last_seen"] > TRACK_TIMEOUT]:
        del tracks[tid]
    best_id, best_iou = None, TRACK_IOU
    for tid, tr in tracks.items():
        score = iou(box, tr["box"])
        if score > best_iou:
            best_id, best_iou = tid, score
    if best_id is None:
        best_id = _next_track_id
        _next_track_id += 1
        tracks[best_id] = {"ev_votes": [], "texts": {}, "plate": None, "conf": 0.0}
    tracks[best_id]["box"] = box
    tracks[best_id]["last_seen"] = now_s
    return best_id


def init_log():
    if not os.path.exists(LOG_FILE):
        with open(LOG_FILE, "w", newline="") as f:
            csv.writer(f).writerow(["Plate", "Entry Time", "Exit Time", "EV Status"])


def write_row(row):
    with open(LOG_FILE, "a", newline="") as f:
        csv.writer(f).writerow(row)
    print("LOGGED:", row)


def known_plate(plate):
    """Match a confirmed read to a plate already in the log, allowing 1 OCR error."""
    if plate in vehicle_db:
        return plate
    for p in vehicle_db:
        if len(p) == len(plate) and edit_distance(p, plate) <= 1:
            return p
    return None


def log_vehicle(plate, ev, now_s):
    """Entry on first confirmation; exit if the plate returns after COOLDOWN_SECONDS."""
    now = datetime.now().strftime("%H:%M:%S")
    existing = known_plate(plate)
    if existing is None:
        vehicle_db[plate] = {"entry": now, "exit": None, "ev": ev, "last_seen": now_s}
        write_row([plate, now, "", "EV" if ev else "Non-EV"])
        return plate
    record = vehicle_db[existing]
    gap = now_s - record["last_seen"]
    record["last_seen"] = now_s
    if record["exit"] is None and gap >= COOLDOWN_SECONDS:
        record["exit"] = now
        write_row([existing, record["entry"], now, "EV" if record["ev"] else "Non-EV"])
    return existing


def update_track(tid, text, conf, valid, ev_now, now_s):
    """Add this frame's votes to the track; confirm the plate when a text wins."""
    tr = tracks[tid]
    tr["ev_votes"].append(ev_now)          # EV vote on EVERY frame, even if OCR failed
    if tr["plate"] is not None:            # already confirmed: just keep it alive
        vehicle_db[tr["plate"]]["last_seen"] = now_s
        return
    if text is None:
        return
    # Valid-format reads count double, so the full plate beats partial reads
    tr["texts"][text] = tr["texts"].get(text, 0) + (2 if valid else 1)
    tr["conf"] = max(tr["conf"], conf)
    best_text, votes = max(tr["texts"].items(), key=lambda kv: kv[1])
    needed = CONFIRM_VOTES * 2 if is_valid_plate(best_text) else CONFIRM_VOTES_INVALID
    if votes >= needed:
        ev = sum(tr["ev_votes"]) > len(tr["ev_votes"]) / 2     # majority vote
        tr["plate"] = log_vehicle(best_text, ev, now_s)


# ---------------------------------------------------------------------------
# Stages 1-2: input + YOLOv8 detection, and the main loop
# ---------------------------------------------------------------------------
GREEN = (0, 200, 0)
WHITE = (255, 255, 255)
YELLOW = (0, 220, 255)


def draw(frame, x1, y1, x2, y2, colour, label):
    cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
    cv2.putText(frame, label, (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)


def process_frame(frame, model, reader, conf=0.5):
    now_s = time.time()
    results = model(frame, conf=conf, verbose=False)[0]
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])   # corner format, pixels
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        tid = match_track((x1, y1, x2, y2), now_s)
        tr = tracks[tid]

        ev_now, ratio = is_ev_plate(crop)        # colour check on every frame
        if tr["plate"] is None:                  # OCR only until the plate is confirmed
            text, ocr_conf, valid = read_plate(reader, crop)
        else:
            text, ocr_conf, valid = None, 0.0, False
        update_track(tid, text, ocr_conf, valid, ev_now, now_s)

        if tr["plate"] is not None:              # confirmed: show the logged decision
            ev = vehicle_db[tr["plate"]]["ev"]
            draw(frame, x1, y1, x2, y2, GREEN if ev else WHITE,
                 f"#{tid} {tr['plate']} {'EV' if ev else 'Non-EV'}")
        else:                                    # still voting
            votes = sum(tr["ev_votes"])
            label = f"#{tid} {text or 'reading...'} EV {votes}/{len(tr['ev_votes'])} g={ratio:.2f}"
            draw(frame, x1, y1, x2, y2, GREEN if ev_now else YELLOW, label)
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, help="'webcam', image path or video path")
    parser.add_argument("--weights", default="best.pt", help="custom-trained YOLOv8 plate model")
    parser.add_argument("--conf", type=float, default=0.5)
    parser.add_argument("--display", action="store_true")
    parser.add_argument("--gpu", action="store_true", help="run EasyOCR on GPU if available")
    parser.add_argument("--camera", type=int, default=0, help="webcam index (try 1 if 0 fails)")
    args = parser.parse_args()

    model = YOLO(args.weights)
    reader = easyocr.Reader(["en"], gpu=args.gpu)  # paper: EasyOCR on CPU (4 GB VRAM limit)
    init_log()

    # Image mode: one frame, then exit
    if args.source.lower().endswith((".jpg", ".jpeg", ".png")):
        frame = cv2.imread(args.source)
        out = process_frame(frame, model, reader, args.conf)
        cv2.imwrite("output_0.jpg", out)
        return

    # Webcam / video mode: loop until end of file or ESC
    cap = cv2.VideoCapture(args.camera if args.source == "webcam" else args.source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open source: {args.source}")
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        out = process_frame(frame, model, reader, args.conf)
        if args.display:
            cv2.imshow("ANPR", out)
            if cv2.waitKey(1) == 27:  # ESC
                break
        else:
            cv2.imwrite(f"output_{n}.jpg", out)  # headless mode
        n += 1
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()