# test_kp.py
import cv2, time
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
def extract_keypoints(results):
    if results.multi_hand_landmarks and len(results.multi_hand_landmarks) > 0:
        hand = results.multi_hand_landmarks[0]
        kp=[]
        for lm in hand.landmark:
            kp.extend([lm.x, lm.y, lm.z])
        return np.array(kp)
    return np.zeros(21*3)

cap = cv2.VideoCapture(0)
with mp_hands.Hands(min_detection_confidence=0.5, min_tracking_confidence=0.5) as hands:
    start = time.time()
    printed = False
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Camera read failed")
            break
        h,w = frame.shape[:2]
        # show full frame (no crop)
        cv2.putText(frame, "Show your hand near camera. Press q to quit.", (10,30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(img_rgb)
        kps = extract_keypoints(results)
        # Print once every 1s
        if time.time() - start > 1 and not printed:
            print("Keypoints length:", len(kps))
            print("Keypoints sample:", kps[:12])
            printed = True
        # Visual on screen: landmark draw if detected
        if results.multi_hand_landmarks:
            for lm in results.multi_hand_landmarks[0].landmark[:5]:
                x = int(lm.x*w); y = int(lm.y*h)
                cv2.circle(frame, (x,y), 6, (0,0,255), -1)
            cv2.putText(frame, "HAND DETECTED", (10,70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
        cv2.imshow("KP Test", frame)
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break
cap.release()
cv2.destroyAllWindows()
