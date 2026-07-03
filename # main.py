# main.py
"""
Real-Time PPE Detection System (single-file)
- Uses ultralytics YOLO for person + PPE detection when model contains PPE classes.
- Fallback heuristics:
    - Safety vest: color segmentation (bright orange / yellow)
    - Helmet: simple head ROI color/shape heuristic
- Logs incidents to logs/log.txt
- Basic Tkinter GUI (Start / Stop / View Logs)
"""

import os
import cv2
import time
import threading
import datetime
import argparse
import numpy as np
from pathlib import Path
from queue import Queue, Empty

# Install ultralytics (YOLOv8) and playsound before running:
# pip install ultralytics opencv-python numpy playsound pillow
try:
    from ultralytics import YOLO
except Exception as e:
    YOLO = None
    print("Warning: ultralytics YOLO not available. Install with `pip install ultralytics` if you want model-based detection.")

# playsound for audio alert (optional)
try:
    from playsound import playsound
except Exception as e:
    playsound = None

# Tkinter for a simple GUI
try:
    import tkinter as tk
    from tkinter import scrolledtext, filedialog, messagebox
except Exception:
    tk = None

# ---------- Configuration ----------
MODEL_PATH_DEFAULT = "yolov8n.pt"  # fallback (COCO) - change to PPE model if you have one
LOGS_DIR = Path("logs")
LOGS_DIR.mkdir(exist_ok=True)
LOG_FILE = LOGS_DIR / "log.txt"
ALERT_SOUND = "alert.mp3"  # optional: supply an mp3 file or comment out playsound call
FPS_REPORT_INTERVAL = 2.0  # seconds

# Confidence threshold for model detections
DETECT_CONF_THRESH = 0.6

# Color thresholds for vest detection (HSV ranges for orange / yellow high-visibility)
# Tweak if needed for your video / lighting
HSV_VEST_RANGES = [
    # orange-ish
    ((5, 120, 120), (20, 255, 255)),
    # yellow-ish
    ((20, 100, 120), (35, 255, 255))
]


# ---------- Utility Functions ----------
def log_incident(text: str):
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    LOGS_DIR.mkdir(exist_ok=True)
    with open(LOG_FILE, "a") as f:
        f.write(f"{ts} - {text}\n")


def play_alert_sound():
    if playsound is None:
        return
    if not os.path.exists(ALERT_SOUND):
        return
    try:
        playsound(ALERT_SOUND, block=False)
    except Exception:
        # some playsound implementations don't accept block keyword; try again safely
        try:
            playsound(ALERT_SOUND)
        except Exception:
            pass


def ensure_model_available(model_path):
    if YOLO is None:
        raise RuntimeError("Ultralytics YOLO not installed. Run `pip install ultralytics`.")
    if not os.path.exists(model_path):
        # if it's a known alias like "yolov8n.pt", ultralytics will attempt to download.
        # We'll still let YOLO try to load it; but warn user.
        print(f"Model file '{model_path}' not found locally. YOLO may attempt to download it from ultralytics hub.")


# ---------- Heuristics for Vest & Helmet ----------
def detect_vest_color(image, person_bbox):
    """
    Simple color-based vest detection in the lower head / upper torso region.
    person_bbox: (x1, y1, x2, y2)
    Returns True if high-confidence vest color region is found.
    """
    x1, y1, x2, y2 = map(int, person_bbox)
    h = y2 - y1
    w = x2 - x1
    if h <= 0 or w <= 0:
        return False
    # ROI: upper-middle of person bounding box (covers torso)
    roi_y1 = y1 + int(0.25 * h)
    roi_y2 = y1 + int(0.65 * h)
    roi_x1 = x1 + int(0.05 * w)
    roi_x2 = x2 - int(0.05 * w)
    roi = image[roi_y1:roi_y2, roi_x1:roi_x2]
    if roi.size == 0:
        return False

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask_total = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for (low, high) in HSV_VEST_RANGES:
        low = np.array(low, dtype=np.uint8)
        high = np.array(high, dtype=np.uint8)
        mask = cv2.inRange(hsv, low, high)
        mask_total = cv2.bitwise_or(mask_total, mask)

    # compute proportion of pixels that match vest colors
    ratio = (np.count_nonzero(mask_total) / mask_total.size)
    # Tune threshold; 0.05 = 5% area; adjust as necessary
    return ratio > 0.05


def detect_helmet_simple(image, person_bbox):
    """
    Very simple heuristic to detect helmet-like region:
    - Look at head ROI (top 20% of person box)
    - Check for bright-colored/contrasting region near top of head
    - Use circular Hough or contour area heuristics
    Returns True/False
    """
    x1, y1, x2, y2 = map(int, person_bbox)
    h = max(1, y2 - y1)
    w = max(1, x2 - x1)
    head_y1 = y1
    head_y2 = y1 + int(0.22 * h)  # top 22% area for head
    head_x1 = x1 + int(0.12 * w)
    head_x2 = x2 - int(0.12 * w)
    head_roi = image[head_y1:head_y2, head_x1:head_x2]
    if head_roi.size == 0:
        return False

    gray = cv2.cvtColor(head_roi, cv2.COLOR_BGR2GRAY)
    # blur and threshold to find bright regions (helmets often have bright colors)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 150, 255, cv2.THRESH_BINARY)

    # find contours and check if any reasonably-sized blob exists
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    areas = [cv2.contourArea(c) for c in contours]
    if not areas:
        return False
    max_area = max(areas)
    # relative area threshold w.r.t head ROI
    rel = max_area / (head_roi.shape[0] * head_roi.shape[1])
    # tune: if a significant bright blob present (helmet), return True
    return rel > 0.08


# ---------- Detection Thread ----------
class PPEDetector:
    def __init__(self, model_path=MODEL_PATH_DEFAULT, source=0, use_gui=False, play_sound=False):
        self.model_path = model_path
        self.source = source
        self.use_gui = use_gui
        self.play_sound = play_sound
        self.running = False
        self.model = None
        self.thread = None
        self.frame_queue = Queue(maxsize=1)
        self.fps = 0.0

    def load_model(self):
        if YOLO is None:
            raise RuntimeError("Ultralytics YOLO not installed.")
        ensure_model_available(self.model_path)
        print(f"Loading model: {self.model_path} ...")
        self.model = YOLO(self.model_path)
        print("Model loaded.")

    def start(self):
        if self.running:
            return
        self.running = True
        if self.model is None:
            try:
                self.load_model()
            except Exception as e:
                print("Warning: unable to load model. Model-based detection disabled.", e)
                self.model = None
        self.thread = threading.Thread(target=self._run_loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=2.0)
            self.thread = None

    def _run_loop(self):
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            print("Error: video source not opened:", self.source)
            self.running = False
            return

        last_report = time.time()
        frames = 0

        while self.running:
            ret, frame = cap.read()
            if not ret:
                print("Stream ended or cannot read frame.")
                break
            frames += 1

            # Optionally resize for speed
            orig_h, orig_w = frame.shape[:2]
            # run detection with YOLO if model exists
            persons = []  # keep boxes for persons
            ppe_model_detected = False

            if self.model is not None:
                # Ultralytics returns results; using model.predict or model(frame) works.
                results = self.model(frame, verbose=False, stream=False, conf=DETECT_CONF_THRESH)
                # results may be a list-like; use the first (frame) result
                r = results[0]
                # for each bbox check cls
                # r.boxes contains xyxy, conf, cls
                if hasattr(r, "boxes") and len(r.boxes) > 0:
                    for box in r.boxes:
                        cls = int(box.cls.cpu().numpy()) if hasattr(box.cls, "cpu") else int(box.cls)
                        conf = float(box.conf.cpu().numpy()) if hasattr(box.conf, "cpu") else float(box.conf)
                        xyxy = box.xyxy[0].cpu().numpy() if hasattr(box.xyxy, "cpu") else box.xyxy[0].numpy()
                        x1, y1, x2, y2 = xyxy
                        # COCO person class is 0 in many setups; but class indices vary by model.
                        # We'll attempt to map by name if possible
                        class_name = None
                        try:
                            class_name = self.model.names[cls]
                        except Exception:
                            class_name = str(cls)
                        # If model has PPE classes (e.g., 'helmet', 'hardhat', 'vest'), handle them.
                        if class_name in ("person", "Person", "person " ) or str(class_name).lower() == "person":
                            persons.append((x1, y1, x2, y2, conf))
                        # collect PPE boxes to try direct detection
                        # We'll reuse variable ppe_model_detected if we see helmet/vest classes
                        # but we still want person boxes to check adjacency
                        # Save detections in results for model-based PPE detection later
                    ppe_model_detected = True

            # if modelless or fallback, detect persons by simple HOG or using a default fallback
            if not persons:
                # try OpenCV's DNN / HOG people detector could be used as fallback
                # For simplicity, skip heavy fallback: assume YOLO model is present. If not, try naive background or skip.
                pass

            # For each detected person, check for PPE using model predictions if available, otherwise heuristics
            annotated = frame.copy()
            for idx, (x1, y1, x2, y2, person_conf) in enumerate(persons):
                x1_i, y1_i, x2_i, y2_i = map(int, (x1, y1, x2, y2))
                # default states
                helmet_ok = False
                vest_ok = False

                # Try model-based PPE detection in the region of person (if model used and contains PPE classes)
                if self.model is not None:
                    # Run detection restricted to person bbox (faster: provide ROI)
                    # Crop and run model again in small ROI to detect small classes
                    margin = 10
                    rx1 = max(0, x1_i - margin)
                    ry1 = max(0, y1_i - margin)
                    rx2 = min(orig_w - 1, x2_i + margin)
                    ry2 = min(orig_h - 1, y2_i + margin)
                    roi = frame[ry1:ry2, rx1:rx2]
                    try:
                        r2 = self.model(roi, verbose=False, conf=DETECT_CONF_THRESH)
                        # iterate results
                        res2 = r2[0]
                        if hasattr(res2, "boxes"):
                            for box in res2.boxes:
                                cls = int(box.cls.cpu().numpy()) if hasattr(box.cls, "cpu") else int(box.cls)
                                name = self.model.names.get(cls, str(cls))
                                if name.lower() in ("helmet", "hardhat", "hard hat", "safety helmet"):
                                    helmet_ok = True
                                if name.lower() in ("vest", "safety vest", "high vis vest", "reflective vest"):
                                    vest_ok = True
                    except Exception:
                        # model ROI detection failed; fallback to heuristics
                        pass

                # Heuristic fallback for vest & helmet
                if not vest_ok:
                    vest_ok = detect_vest_color(frame, (x1, y1, x2, y2))
                if not helmet_ok:
                    helmet_ok = detect_helmet_simple(frame, (x1, y1, x2, y2))

                compliant = helmet_ok and vest_ok

                # Draw boxes and labels
                color = (0, 255, 0) if compliant else (0, 0, 255)  # green or red
                cv2.rectangle(annotated, (x1_i, y1_i), (x2_i, y2_i), color, 2)
                label = f"Person #{idx+1}: "
                if compliant:
                    label += "Compliant"
                else:
                    missing = []
                    if not helmet_ok:
                        missing.append("Helmet")
                    if not vest_ok:
                        missing.append("Vest")
                    label += "Missing: " + ", ".join(missing)
                cv2.putText(annotated, label, (x1_i, max(10, y1_i - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                # If not compliant, log and play sound
                if not compliant:
                    log_incident(f"Person {idx+1} - {label}")
                    if self.play_sound:
                        play_alert_sound()

            # show frame
            cv2.imshow("PPE Detection", annotated)
            # handle key events
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                self.running = False
                break

            # FPS reporting
            now = time.time()
            if (now - last_report) >= FPS_REPORT_INTERVAL:
                self.fps = frames / (now - last_report)
                frames = 0
                last_report = now
                # print fps approx
                # print(f"FPS: {self.fps:.1f}")

        cap.release()
        cv2.destroyAllWindows()
        self.running = False


# ---------- Simple Tkinter GUI ----------
class PPEAppGUI:
    def __init__(self, detector: PPEDetector):
        if tk is None:
            raise RuntimeError("tkinter not available.")
        self.detector = detector
        self.root = tk.Tk()
        self.root.title("PPE Detection - Control Panel")
        self.root.geometry("480x360")

        self._build_ui()
        # Start a thread to periodically update status
        self._alive = True
        self.update_thread = threading.Thread(target=self._update_loop, daemon=True)
        self.update_thread.start()

    def _build_ui(self):
        frm = tk.Frame(self.root)
        frm.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)

        self.start_btn = tk.Button(frm, text="Start Detection", command=self.start_detection, width=20)
        self.start_btn.pack(pady=6)

        self.stop_btn = tk.Button(frm, text="Stop Detection", command=self.stop_detection, width=20)
        self.stop_btn.pack(pady=6)

        self.load_model_btn = tk.Button(frm, text="Load Model...", command=self.load_model_dialog, width=20)
        self.load_model_btn.pack(pady=6)

        self.sound_var = tk.BooleanVar(value=self.detector.play_sound)
        self.sound_chk = tk.Checkbutton(frm, text="Play audio alerts", var=self.sound_var, command=self.toggle_sound)
        self.sound_chk.pack(pady=6)

        tk.Label(frm, text="Logs").pack(pady=(12, 0))
        self.log_text = scrolledtext.ScrolledText(frm, height=8, state=tk.DISABLED)
        self.log_text.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        btnfrm = tk.Frame(frm)
        btnfrm.pack(fill=tk.X, pady=(6, 0))

        self.view_logs_btn = tk.Button(btnfrm, text="Open Log File", command=self.open_log_file)
        self.view_logs_btn.pack(side=tk.LEFT, padx=4)

        self.clear_logs_btn = tk.Button(btnfrm, text="Clear Log File", command=self.clear_logs)
        self.clear_logs_btn.pack(side=tk.RIGHT, padx=4)

        # status bar
        self.status_var = tk.StringVar(value="Idle")
        self.status_lbl = tk.Label(self.root, textvariable=self.status_var, bd=1, relief=tk.SUNKEN, anchor=tk.W)
        self.status_lbl.pack(side=tk.BOTTOM, fill=tk.X)

    def start_detection(self):
        if not self.detector.running:
            try:
                self.detector.start()
                self.status_var.set("Running")
            except Exception as e:
                messagebox.showerror("Error", f"Unable to start detector: {e}")
        else:
            messagebox.showinfo("Info", "Detector already running.")

    def stop_detection(self):
        if self.detector.running:
            self.detector.stop()
            self.status_var.set("Stopped")
        else:
            messagebox.showinfo("Info", "Detector not running.")

    def load_model_dialog(self):
        path = filedialog.askopenfilename(title="Select YOLO model (.pt)", filetypes=[("PyTorch model", "*.pt"), ("All files", "*.*")])
        if path:
            self.detector.model_path = path
            # reload model next time start() is called
            messagebox.showinfo("Model", f"Model set to: {path}")

    def toggle_sound(self):
        self.detector.play_sound = self.sound_var.get()

    def open_log_file(self):
        if not LOG_FILE.exists():
            messagebox.showinfo("Logs", "No log file yet.")
            return
        # open in default text editor if possible, else show in GUI
        try:
            # On windows, os.startfile; on macos/linux use xdg-open/open
            if os.name == "nt":
                os.startfile(str(LOG_FILE))
            elif sys.platform == "darwin":
                os.system(f"open '{LOG_FILE}'")
            else:
                os.system(f"xdg-open '{LOG_FILE}'")
        except Exception:
            # fallback to showing content in GUI window
            with open(LOG_FILE, "r") as f:
                content = f.read()
            top = tk.Toplevel(self.root)
            st = scrolledtext.ScrolledText(top, width=80, height=30)
            st.insert("1.0", content)
            st.configure(state=tk.DISABLED)
            st.pack(fill=tk.BOTH, expand=True)

    def clear_logs(self):
        if messagebox.askyesno("Confirm", "Clear logs?"):
            if LOG_FILE.exists():
                LOG_FILE.unlink()
            self.log_text.configure(state=tk.NORMAL)
            self.log_text.delete("1.0", tk.END)
            self.log_text.configure(state=tk.DISABLED)

    def _update_loop(self):
        # periodically update log box and status
        while self._alive:
            try:
                if LOG_FILE.exists():
                    with open(LOG_FILE, "r") as f:
                        data = f.read()
                    self.log_text.configure(state=tk.NORMAL)
                    self.log_text.delete("1.0", tk.END)
                    self.log_text.insert("1.0", data[-2000:])  # show last ~2000 chars
                    self.log_text.configure(state=tk.DISABLED)
            except Exception:
                pass
            status = "Running" if self.detector.running else "Idle"
            status += f"  | Model: {os.path.basename(self.detector.model_path)}"
            self.status_var.set(status)
            time.sleep(1.0)

    def run(self):
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.mainloop()

    def _on_close(self):
        if self.detector.running:
            self.detector.stop()
        self._alive = False
        self.root.destroy()


# ---------- CLI entrypoint ----------
def main():
    parser = argparse.ArgumentParser(description="Real-Time PPE Detection System")
    parser.add_argument("--model", type=str, default=MODEL_PATH_DEFAULT, help="Path to YOLO model (.pt) or model alias")
    parser.add_argument("--source", type=str, default="0", help="Video source: 0 (webcam) or path to video file")
    parser.add_argument("--no-gui", action="store_true", help="Run without GUI (direct OpenCV window only)")
    parser.add_argument("--play-sound", action="store_true", help="Play audio alerts on non-compliance")
    args = parser.parse_args()

    # parse source
    try:
        src = int(args.source)
    except ValueError:
        src = args.source

    detector = PPEDetector(model_path=args.model, source=src, use_gui=not args.no_gui, play_sound=args.play_sound)

    if args.no_gui or tk is None:
        # run headless - start detector and block until finished
        detector.start()
        print("Press 'q' in the OpenCV window to quit.")
        # join until detector stops
        while detector.running:
            time.sleep(0.2)
        print("Exiting.")
    else:
        # start GUI
        app = PPEAppGUI(detector)
        app.run()


if __name__ == "__main__":
    main()
