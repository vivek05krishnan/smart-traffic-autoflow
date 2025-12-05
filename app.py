# app.py — fixed full file
import os
import cv2
import time
import yaml
import csv
import threading
import numpy as np
from datetime import datetime
from flask import Flask, Response, render_template, jsonify, request
import serial

# ---------------- GLOBALS ----------------
system_running = False
controller_thread = None

# -----------------SLEEP--------------------

def safe_sleep(seconds):
    step = 0.2  # sleep for small steps (0.2 seconds)
    waited = 0
    while waited < seconds and system_running:
        time.sleep(step)
        waited += step


# ---------------- ESP32 SETUP ----------------
def find_serial_port():
    import glob
    ports = glob.glob("/dev/tty.*")
    for p in ports:
        if "usbserial" in p.lower() or "usbmodem" in p.lower() or "slab" in p.lower():
            return p
    return None

SERIAL_PORT = find_serial_port() or "/dev/tty.usbserial-0001"
BAUDRATE = 115200

try:
    esp = serial.Serial(SERIAL_PORT, BAUDRATE, timeout=1)
    time.sleep(2)  # let ESP32 reset
    esp.reset_input_buffer()
    esp.reset_output_buffer()
    print(f"✅ Connected to ESP32 on {SERIAL_PORT}")

    esp.write(b"PING\n")
    time.sleep(0.2)
    esp.write(b"PING\n")
    print("📡 Sent wake-up ping to ESP32.")
except Exception as e:
    esp = None
    print(f"⚠️ Could not connect to ESP32: {e}")

def send_serial_message(msg: str):
    """Safely send a message to ESP32 (fixed version)."""
    global esp
    if not esp:
        print("⚠️ ESP32 not connected. Would send:", msg)
        return
    try:
        esp.reset_input_buffer()       
        esp.write((msg + "\n").encode())
        esp.flush()                   
        time.sleep(0.01)               
        print("📤 Sent to ESP32:", msg)
    except Exception as e:
        print("⚠️ Failed to send to ESP32:", e)

def send_signal_to_esp(direction: str, state: str):
    """
    direction: 'N','E','S','W' or 'ALL'
    state: 'GREEN_ON','GREEN_OFF','GREEN','RED','YELLOW','ALL:OFF'
    """
    if direction == "ALL":
        send_serial_message("ALL:OFF")
    else:
      
        send_serial_message(f"{direction}:{state}")

# ---------------- YOLO / CONFIG ----------------
try:
    from ultralytics import YOLO
except ImportError:
    raise SystemExit("❌ Run: pip install ultralytics")

CONFIG_FILE = "config.yaml"

def load_config():
    with open(CONFIG_FILE, "r") as f:
        return yaml.safe_load(f)

cfg = load_config()

DIRECTIONS = ["N", "E", "S", "W"]
raw_videos = cfg.get("video_files", {})
VIDEO_FILES = {d: raw_videos.get(d, cfg.get("video_file", "sample0.mp4")) for d in DIRECTIONS}
ALLOWED_CLASSES = set(cfg.get("allowed_classes", []))

# ---------------- FLASK / SHARED ----------------
app = Flask(__name__)
yolo_model = None
output_frames = {d: np.zeros((cfg["frame_height"], cfg["frame_width"], 3), np.uint8) for d in DIRECTIONS}
frames_lock = threading.Lock()
vehicle_counts = {d: 0 for d in DIRECTIONS}
counts_lock = threading.Lock()

signal_state = {
    "current": "N",
    "remaining": 0,
    "lights": {d: "RED" for d in DIRECTIONS},
    "phase": "Stopped",
    "phase_progress": 0.0,
}
signal_lock = threading.Lock()

# ---------------- AOI ----------------
def default_aoi():
    w, h = cfg["frame_width"], cfg["frame_height"]
    return np.array([
        [int(w*0.2), int(h*0.3)],
        [int(w*0.8), int(h*0.3)],
        [int(w*0.8), int(h*0.9)],
        [int(w*0.2), int(h*0.9)],
    ], np.int32)

AOIS = {d: np.load(f"aoi_{d}.npy") if os.path.exists(f"aoi_{d}.npy") else default_aoi() for d in DIRECTIONS}

# ---------------- HELPERS ----------------
def compute_green_time(count):
    raw = cfg["default_green"] + int((count - cfg["threshold"]) * cfg["green_scale_per_vehicle"])
    return max(cfg["min_green"], min(raw, cfg["max_green"]))

def log_to_csv(phase, count, green):
    exists = os.path.exists(cfg["log_csv"])
    with open(cfg["log_csv"], "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not exists:
            writer.writerow(["timestamp", "phase", "vehicle_count", "green_time"])
        writer.writerow([datetime.now().isoformat(), phase, count, green])

# ---------------- CAMERA THREAD ----------------
def process_camera(direction):
    cap = cv2.VideoCapture(VIDEO_FILES[direction])
    aoi = AOIS[direction]
    frame_i = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            time.sleep(0.05)
            continue
        frame = cv2.resize(frame, (cfg["frame_width"], cfg["frame_height"]))
        frame_i += 1
        if frame_i % max(1, cfg.get("detect_every_n_frames", 2)) == 0:
            conf_val = float(cfg.get("confidence_threshold", 0.5))
            try:
                results = yolo_model(frame, conf=conf_val, verbose=False)
            except Exception as e:
                results = []
                print("⚠️ YOLO detection error:", e)
            count = 0
            for r in results:
                for box in getattr(r, "boxes", []):
                    cls = int(box.cls[0])
                    name = r.names[cls]
                    if ALLOWED_CLASSES and name not in ALLOWED_CLASSES:
                        continue
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cx, cy = (x1+x2)//2, (y1+y2)//2
                    if cv2.pointPolygonTest(aoi, (cx, cy), False) >= 0:
                        count += 1
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 1)
            with counts_lock:
                vehicle_counts[direction] = count
        cv2.polylines(frame, [aoi], True, (0, 0, 255), 2)
        cv2.putText(frame, f"{direction}: {vehicle_counts[direction]}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        with frames_lock:
            output_frames[direction] = frame.copy()
        time.sleep(0.02)

# ---------------- MJPEG STREAM ----------------
def generate_frames(direction):
    delay = 1.0 / max(1, cfg.get("mjpeg_fps", 5))
    while True:
        with frames_lock:
            frame = output_frames[direction]
        _, encoded = cv2.imencode(".jpg", frame)
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + encoded.tobytes() + b"\r\n")
        time.sleep(delay)

# ---------------- SIGNAL CONTROLLER ----------------
def signal_controller():
    global system_running
    opposite = {"N": "S", "S": "N", "E": "W", "W": "E"}
    names = {"N": "North", "E": "East", "S": "South", "W": "West"}

    while system_running:
        for direction in DIRECTIONS:
            if not system_running:
                send_signal_to_esp("ALL", "OFF")
                return

            with counts_lock:
                count = vehicle_counts[direction]
            total_green = compute_green_time(count)
            # ensure at least 1s for right and straight split
            right_phase = max(1, int(total_green * 0.6))
            straight_phase = max(1, total_green - right_phase)

            # ---------- PHASE A: Right-turn (blink green only) ----------
            phase_name = f"{names[direction]} → Right Turn (Blink)"
            with signal_lock:
                for d in DIRECTIONS:
                    signal_state["lights"][d] = "GREEN" if d == direction else "RED"
                signal_state["current"] = direction
                signal_state["remaining"] = right_phase
                signal_state["phase"] = phase_name
                signal_state["phase_progress"] = 0.0
            log_to_csv(phase_name, count, right_phase)
            print(f"▶️ {phase_name} for {right_phase}s")

            # blink green ON/OFF for direction; keep other directions RED (RED stays ON)
            for sec in range(right_phase):
                if not system_running:
                    send_signal_to_esp("ALL", "OFF")
                    return
                # GREEN ON
                send_signal_to_esp(direction, "GREEN_ON")
                # ensure others are RED
                for d in DIRECTIONS:
                    if d != direction:
                        send_signal_to_esp(d, "RED")
                with signal_lock:
                    signal_state["remaining"] = right_phase - sec
                    signal_state["phase_progress"] = sec / right_phase
                safe_sleep(0.5)
                # GREEN OFF (only turns green off, NOT red on)
                send_signal_to_esp(direction, "GREEN_OFF")
                # keep others RED
                for d in DIRECTIONS:
                    if d != direction:
                        send_signal_to_esp(d, "RED")
                safe_sleep(0.5)

            # short yellow for safety before straight phase
            send_signal_to_esp(direction, "YELLOW")
            safe_sleep(2)
            # ensure all red for 1s
            send_signal_to_esp("ALL", "RED")
            safe_sleep(1)

            # ---------- PHASE B: Straight + Opposite (steady green) ----------
            opp = opposite[direction]
            phase_name = f"{names[direction]} + {names[opp]} → Straight"
            with counts_lock:
                total_vehicles = vehicle_counts[direction] + vehicle_counts[opp]
            with signal_lock:
                signal_state["current"] = f"{direction}+{opp}"
                signal_state["phase"] = phase_name
                signal_state["remaining"] = straight_phase
                signal_state["phase_progress"] = 0.0
                for d in DIRECTIONS:
                    signal_state["lights"][d] = "GREEN" if d in [direction, opp] else "RED"

            # set both directions to steady green, others red
            for d in DIRECTIONS:
                if d in [direction, opp]:
                    send_signal_to_esp(d, "GREEN_ON")
                else:
                    send_signal_to_esp(d, "RED")

            log_to_csv(phase_name, total_vehicles, straight_phase)
            print(f"▶️ {phase_name} for {straight_phase}s")

            for sec in range(straight_phase):
                if not system_running:
                    send_signal_to_esp("ALL", "OFF")
                    return
                with signal_lock:
                    signal_state["remaining"] = straight_phase - sec
                    signal_state["phase_progress"] = sec / straight_phase
                time.sleep(1)

            # yellow then all red
            for d in DIRECTIONS:
                if d in [direction, opp]:
                    send_signal_to_esp(d, "YELLOW")
                else:
                    send_signal_to_esp(d, "RED")
            time.sleep(2)
            send_signal_to_esp("ALL", "RED")
            time.sleep(1)

# ---------------- ROUTES ----------------
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/signal_state")
def sig():
    with signal_lock:
        return jsonify(signal_state)

@app.route("/video_feed/<d>")
def video_feed(d):
    d = d.upper()
    if d not in DIRECTIONS:
        return "Invalid", 404
    return Response(generate_frames(d), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/vehicle_count")
def vehicle_count():
    with counts_lock:
        return jsonify(vehicle_counts)

@app.route("/start_system", methods=["POST"])
def start_system():
    global system_running, controller_thread
    if not system_running:
        system_running = True
        controller_thread = threading.Thread(target=signal_controller, daemon=True)
        controller_thread.start()
        print("✅ System started")
    return jsonify({"status": "running"})

@app.route("/stop_system", methods=["POST"])
def stop_system():
    global system_running
    if system_running:
        print("🛑 Stopping system...")
        system_running = False
        time.sleep(0.3)  # give controller loop time to stop

        with signal_lock:
            for d in DIRECTIONS:
                signal_state["lights"][d] = "RED"
            signal_state["phase"] = "Stopped"
            signal_state["remaining"] = 0
            signal_state["phase_progress"] = 0.0

        send_serial_message("ALL:OFF")  # ensure all lights off
        print("✅ System fully stopped and lights OFF.")
        return jsonify({"status": "stopped"})
    else:
        send_serial_message("ALL:OFF")  # just to be sure
        return jsonify({"status": "already_stopped"})

# ---------------- EMERGENCY OVERRIDE ----------------
# ---------------- EMERGENCY OVERRIDE ----------------
@app.route("/emergency/<direction>", methods=["POST"])
def emergency_override(direction):
    """Manual emergency override — activates chosen direction GREEN, others RED."""
    direction = direction.upper()
    if direction not in DIRECTIONS:
        return jsonify({"error": "Invalid direction"}), 400

    global system_running
    system_running = False  # pause normal cycle

    # ✅ Step 1: Wake ESP32 instantly
    try:
        send_serial_message("PING")
        time.sleep(0.05)
    except Exception:
        print("⚠️ ESP PING failed")

    # ✅ Step 2: Turn all red first (safe)
    send_serial_message("ALL:RED")
    time.sleep(0.05)

    # ✅ Step 3: Activate only the selected direction
    send_serial_message(f"{direction}:ON")

    # ✅ Step 4: Update the web dashboard
    with signal_lock:
        for d in DIRECTIONS:
            signal_state["lights"][d] = "GREEN" if d == direction else "RED"
        signal_state["current"] = direction
        signal_state["phase"] = f"🚑 Emergency Override: {direction}"
        signal_state["remaining"] = 0
        signal_state["phase_progress"] = 1.0

    print(f"🚨 Emergency override → {direction} GREEN, others RED")
    return jsonify({"status": f"{direction} green, others red"})



# ---------------- RESUME NORMAL MODE ----------------
@app.route("/resume_normal", methods=["POST"])
def resume_normal():
    """Resume normal automatic signal control after an emergency."""
    global system_running, controller_thread
    if not system_running:
        system_running = True
        controller_thread = threading.Thread(target=signal_controller, daemon=True)
        controller_thread.start()
        print("🔁 Resuming normal system operation.")

    with signal_lock:
        signal_state["phase"] = "Resuming Normal Operation"
        signal_state["remaining"] = 0
        signal_state["phase_progress"] = 0.0

    send_signal_to_esp("ALL", "RED")
    return jsonify({"status": "resumed"})


# ---------------- MAIN ----------------
if __name__ == "__main__":
    print(" Loading YOLO model...")
    yolo_model = YOLO("best.pt")
    # disable potential fusion issues on some platforms (safe no-op)
    try:
        yolo_model.model.fuse = lambda *a, **kw: yolo_model.model
    except Exception:
        pass

    for d in DIRECTIONS:
        threading.Thread(target=process_camera, args=(d,), daemon=True).start()

    # start with all off
    send_signal_to_esp("ALL", "OFF")
    print("✅ System ready. Waiting for 'Start' command from web interface...")
    app.run(host="0.0.0.0", port=5001, debug=False, threaded=True)
