import os
import cv2
import sys
import time

# === Config ===
directory = 'Image'
letters = [chr(ord('A') + i) for i in range(26)]  # A..Z
window_name = "data"
roi_name = "ROI"

# Ensure main directory and subfolders exist
if not os.path.exists(directory):
    os.makedirs(directory)
for L in letters:
    folder = os.path.join(directory, L)
    if not os.path.exists(folder):
        os.makedirs(folder)

# Try opening camera with different options
def open_camera():
    # On Windows, CAP_DSHOW can be more reliable
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    for backend in backends:
        try:
            cap = cv2.VideoCapture(0, backend)
            time.sleep(0.5)
            if cap is not None and cap.isOpened():
                print(f"Opened camera with backend {backend}")
                return cap
            else:
                print(f"Backend {backend} failed to open camera.")
                if cap:
                    cap.release()
        except Exception as e:
            print(f"Exception opening backend {backend}: {e}")
    # try different indices
    for idx in range(1, 4):
        cap = cv2.VideoCapture(idx)
        if cap is not None and cap.isOpened():
            print(f"Opened camera at index {idx}")
            return cap
        if cap:
            cap.release()
    return None

cap = open_camera()
if cap is None:
    print("ERROR: Could not open any camera. Exiting.")
    print("If you're running inside WSL/remote container or headless environment, GUI/camera won't work.")
    sys.exit(1)

# Main loop
cv2.namedWindow(window_name)
cv2.namedWindow(roi_name)

try:
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            print("Warning: cap.read() returned no frame. Retrying...")
            time.sleep(0.2)
            continue

        # Count files in each folder (dynamic)
        count = {l.lower(): len(os.listdir(os.path.join(directory, l))) for l in letters}

        # Draw ROI rectangle and show windows
        cv2.rectangle(frame, (0, 40), (300, 400), (255, 255, 255), 2)
        roi = frame[40:400, 0:300]  # ensure ROI inside frame

        cv2.imshow(window_name, frame)
        if roi.size != 0:
            cv2.imshow(roi_name, roi)

        key = cv2.waitKey(10) & 0xFF
        if key == ord('q'):
            print("Quitting on 'q'")
            break

        # Save on letter key
        # map keys a..z to uppercase folder names
        if ord('a') <= key <= ord('z'):
            letter_up = chr(key).upper()
            folder = os.path.join(directory, letter_up)
            idx = len(os.listdir(folder))
            filename = os.path.join(folder, f"{idx}.png")
            # Save ROI if non-empty
            if roi.size != 0:
                cv2.imwrite(filename, roi)
                print(f"Saved {filename}")
            else:
                print("ROI empty — not saved")

except KeyboardInterrupt:
    print("Interrupted by user")

finally:
    cap.release()
    cv2.destroyAllWindows()
    print("Released camera and destroyed windows")
