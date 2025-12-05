import cv2
import numpy as np
import yaml

# Load frame size from config
with open("config.yaml", "r") as f:
    cfg = yaml.safe_load(f)
FRAME_W, FRAME_H = cfg["frame_width"], cfg["frame_height"]

points = []
drawing_done = False

def draw_polygon(event, x, y, flags, param):
    global points, drawing_done
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))
    elif event == cv2.EVENT_RBUTTONDOWN:
        drawing_done = True

directions = ["N", "E", "S", "W"]

for d in directions:
    video = cfg["video_files"][d]
    print(f"\n▶ Drawing AOI polygon for {d} ({video})")

    cap = cv2.VideoCapture(video)
    ret, frame = cap.read()
    if not ret:
        print(f"⚠️ Couldn't open {video}")
        continue

    # ✅ Resize frame to same resolution used by app.py
    frame = cv2.resize(frame, (FRAME_W, FRAME_H))
    clone = frame.copy()
    window_name = f"Draw AOI - {d}"

    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, draw_polygon)

    print("🖱️ Left-click to add points | Right-click to finish | 'u' to undo | ESC to cancel")

    while True:
        temp = clone.copy()

        # Draw current polygon
        if len(points) > 1:
            cv2.polylines(temp, [np.array(points, np.int32)], False, (0, 255, 0), 2)

        # Draw closing line preview
        if len(points) > 2:
            cv2.line(temp, points[-1], points[0], (0, 100, 255), 1)

        cv2.putText(temp, f"{len(points)} points", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow(window_name, temp)

        key = cv2.waitKey(20) & 0xFF

        if key == 27:  # ESC
            print("❌ Cancelled.")
            points.clear()
            break
        elif key == ord('u'):
            if points:
                points.pop()
        elif drawing_done:
            if len(points) >= 3:
                polygon = np.array(points, np.int32)
                np.save(f"aoi_{d}.npy", polygon)
                print(f"✅ Saved AOI as aoi_{d}.npy ({len(points)} pts, {FRAME_W}x{FRAME_H})")
            else:
                print("⚠️ Not enough points (need ≥3). Skipped.")
            points.clear()
            drawing_done = False
            break

    cap.release()
    cv2.destroyAllWindows()

print("\n🎯 AOI setup complete! Run your Flask app again to see aligned overlays.")
