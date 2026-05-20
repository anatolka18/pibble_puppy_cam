import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

ROOT_DIR = Path(__file__).parent
MODEL_FOLDER = ROOT_DIR / "models"
FACE_TASK_FILE = MODEL_FOLDER / "face_landmarker.task"
HAND_TASK_FILE = MODEL_FOLDER / "hand_landmarker.task"

def verify_models() -> None:
    if not FACE_TASK_FILE.exists() or not HAND_TASK_FILE.exists():
        print("Model files not found in 'models' folder.")
        print("Please place face_landmarker.task and hand_landmarker.task in the 'models' directory.")
        exit(1)

GESTURE_ASSETS = {
    "neutral": "pibble_neutral.png",
    "think": "pibble_think.png",
    "spit": "pibble_spit.png",
    "silence": "pibble_silence.png",
    "shock": "pibble_scared.png",
    "V": "pibble_V.png"
}

SWITCH_COOLDOWN = 0.15
IDLE_TIMEOUT = 3.0

class ReactionOverlay:
    def __init__(self, asset_folder: str = "./images"):
        self.asset_path = Path(asset_folder)
        self.current_gesture = None
        self.media_type = None
        self.gif_reader = None
        self.static_image = None
        self.canvas_height = 480
        self.canvas_width = 640
        self.asset_path.mkdir(parents=True, exist_ok=True)
        self.idle_frame = self._generate_idle_frame()

    def _generate_idle_frame(self) -> np.ndarray:
        frame = np.zeros((self.canvas_height, self.canvas_width, 3), dtype=np.uint8)
        cv2.putText(frame, "Waiting for gesture...", (50, self.canvas_height // 2),
                    cv2.FONT_HERSHEY_DUPLEX, 0.9, (180, 180, 180), 2)
        return frame

    def set_canvas_size(self, height: int, width: int) -> None:
        self.canvas_height = height
        self.canvas_width = width
        self.idle_frame = self._generate_idle_frame()

    def load_asset(self, gesture: str) -> bool:
        if gesture == self.current_gesture:
            return True
        self._release_resources()
        self.current_gesture = gesture
        if gesture is None or gesture not in GESTURE_ASSETS:
            self.media_type = None
            return False
        filename = GESTURE_ASSETS[gesture]
        full_path = self.asset_path / filename
        if not full_path.exists():
            self.media_type = None
            return False
        if filename.lower().endswith('.gif'):
            self.media_type = 'gif'
            self.gif_reader = cv2.VideoCapture(str(full_path))
            if not self.gif_reader.isOpened():
                self.media_type = None
                return False
        else:
            self.media_type = 'image'
            self.static_image = cv2.imread(str(full_path))
            if self.static_image is None:
                self.media_type = None
                return False
        return True

    def _release_resources(self) -> None:
        if self.gif_reader is not None:
            self.gif_reader.release()
            self.gif_reader = None
        self.static_image = None

    def get_display_frame(self) -> np.ndarray:
        frame = None
        if self.media_type == 'gif' and self.gif_reader is not None:
            ok, frame = self.gif_reader.read()
            if not ok:
                self.gif_reader.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self.gif_reader.read()
                if not ok:
                    frame = None
        elif self.media_type == 'image' and self.static_image is not None:
            frame = self.static_image.copy()
        if frame is None:
            return self.idle_frame.copy()
        return self._resize_to_canvas(frame)

    def _resize_to_canvas(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        scale = self.canvas_height / h
        new_w = int(w * scale)
        scaled = cv2.resize(img, (new_w, self.canvas_height))
        result = np.zeros((self.canvas_height, self.canvas_width, 3), dtype=np.uint8)
        x_offset = max(0, (self.canvas_width - new_w) // 2)
        if new_w > self.canvas_width:
            crop_x = (new_w - self.canvas_width) // 2
            scaled = scaled[:, crop_x:crop_x + self.canvas_width]
            x_offset = 0
        result[:, x_offset:x_offset + scaled.shape[1]] = scaled
        return result

    def shutdown(self) -> None:
        self._release_resources()

def create_face_processor():
    cfg = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(FACE_TASK_FILE)),
        running_mode=vision.RunningMode.IMAGE,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=False,
        num_faces=1
    )
    return vision.FaceLandmarker.create_from_options(cfg)

def create_hand_processor():
    cfg = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(HAND_TASK_FILE)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=2
    )
    return vision.HandLandmarker.create_from_options(cfg)

def fetch_blendshape_score(bs_list: list, target_name: str) -> float:
    for item in bs_list:
        if item.category_name == target_name:
            return item.score
    return 0.0

def is_thinking_pose(face_lmks, hand_lmks_list, blendshapes, distance_thr=0.05) -> bool:
    if not face_lmks or not hand_lmks_list or len(hand_lmks_list) != 1:
        return False
    if blendshapes:
        mouth_open = fetch_blendshape_score(blendshapes, "jawOpen")
        if mouth_open < 0.1:
            return False
    left_corner = face_lmks[61]
    right_corner = face_lmks[291]
    corners = [(left_corner.x, left_corner.y), (right_corner.x, right_corner.y)]
    for hand in hand_lmks_list:
        index_tip = hand[8]
        fx, fy = index_tip.x, index_tip.y
        for cx, cy in corners:
            if np.hypot(fx - cx, fy - cy) < distance_thr:
                return True
    return False

def is_spitting_pose(blendshapes) -> bool:
    if not blendshapes:
        return False
    jaw_open = fetch_blendshape_score(blendshapes, "jawOpen")
    return jaw_open > 0.4

def is_silence_pose(face_lmks, hand_lmks_list, blendshapes, threshold=0.05) -> bool:
    if not face_lmks or not hand_lmks_list or len(hand_lmks_list) != 1:
        return False
    nose_tip = face_lmks[1]
    left_face = face_lmks[234]
    right_face = face_lmks[454]
    face_center_x = (left_face.x + right_face.x) / 2
    nose_offset = abs(nose_tip.x - face_center_x)
    face_width = abs(right_face.x - left_face.x)
    if face_width == 0:
        return False
    is_sideways = (nose_offset / face_width) > 0.15
    if not is_sideways:
        return False
    if blendshapes:
        jaw_open = fetch_blendshape_score(blendshapes, "jawOpen")
        if jaw_open > 0.1:
            return False
    else:
        upper_lip = face_lmks[13]
        lower_lip = face_lmks[14]
        if abs(upper_lip.y - lower_lip.y) > 0.02:
            return False
    upper_lip = face_lmks[13]
    lower_lip = face_lmks[14]
    lip_center = ((upper_lip.x + lower_lip.x) / 2, (upper_lip.y + lower_lip.y) / 2)
    for hand in hand_lmks_list:
        index_tip = hand[8]
        dist = np.hypot(index_tip.x - lip_center[0], index_tip.y - lip_center[1])
        if dist < threshold:
            return True
    return False

def is_shock_pose(face_lmks, hand_lmks_list) -> bool:
    if not face_lmks or len(hand_lmks_list) != 2:
        return False
    nose_tip = face_lmks[1]
    for hand in hand_lmks_list:
        wrist = hand[0]
        if wrist.y > nose_tip.y:
            return False
    return True

def is_victory_gesture(hand_lmks_list) -> bool:
    if not hand_lmks_list:
        return False

    for hand in hand_lmks_list:
        tip_ids = [8, 12, 16, 20, 4]
        mcp_ids = [5, 9, 13, 17, 2]

        tips = [hand[i] for i in tip_ids]
        mcps = [hand[i] for i in mcp_ids]

        distances = [np.hypot(t.x - m.x, t.y - m.y) for t, m in zip(tips, mcps)]
        scale = distances[0]
        if scale < 0.01:
            continue

        norm_dist = [d / scale for d in distances]

        index_extended = norm_dist[0] > 0.4
        middle_extended = norm_dist[1] > 0.4
        ring_curled = norm_dist[2] < 0.7
        pinky_curled = norm_dist[3] < 0.7
        thumb_curled = norm_dist[4] < 0.7

        fingers_spread = abs(tips[0].x - tips[1].x) > 0.05

        if index_extended and middle_extended and ring_curled and pinky_curled and thumb_curled and fingers_spread:
            return True
    return False

def draw_face_landmarks(frame: np.ndarray, landmarks: list) -> None:
    H, W = frame.shape[:2]
    for lm in landmarks:
        x = int(lm.x * W)
        y = int(lm.y * H)
        cv2.circle(frame, (x, y), 2, (255, 100, 100), -1)

def draw_hand_skeleton(frame: np.ndarray, hands_list: list) -> None:
    H, W = frame.shape[:2]
    skeleton = [
        (0,1),(1,2),(2,3),(3,4),
        (0,5),(5,6),(6,7),(7,8),
        (0,9),(9,10),(10,11),(11,12),
        (0,13),(13,14),(14,15),(15,16),
        (0,17),(17,18),(18,19),(19,20),
        (5,9),(9,13),(13,17)
    ]
    palette = [(0,200,200), (200,100,200)]
    for idx, hand in enumerate(hands_list):
        col = palette[idx % len(palette)]
        for a, b in skeleton:
            p1 = hand[a]
            p2 = hand[b]
            pt1 = (int(p1.x * W), int(p1.y * H))
            pt2 = (int(p2.x * W), int(p2.y * H))
            cv2.line(frame, pt1, pt2, col, 2)
        for lm in hand:
            x = int(lm.x * W)
            y = int(lm.y * H)
            cv2.circle(frame, (x, y), 3, col, -1)

def render_status_bar(frame: np.ndarray, detected_list) -> None:
    y_start = frame.shape[0] - 80
    for i, (label, color) in enumerate(detected_list):
        y = y_start + i * 40
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.rectangle(frame, (10, y - th - 5), (20 + tw, y + 5), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, y - th - 5), (20 + tw, y + 5), color, 1)
        cv2.putText(frame, label, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

def main_loop():
    verify_models()
    face_processor = create_face_processor()
    hand_processor = create_hand_processor()
    reaction_overlay = ReactionOverlay("./images")
    webcam = cv2.VideoCapture(0)
    if not webcam.isOpened():
        return
    ok, test_frame = webcam.read()
    if ok:
        hh, ww = test_frame.shape[:2]
        reaction_overlay.set_canvas_size(hh, ww)

    current_reaction = None
    next_reaction = None
    last_switch_time = 0.0
    last_gesture_time = time.time()

    while True:
        ret, frame_raw = webcam.read()
        if not ret:
            break
        frame = cv2.flip(frame_raw, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        face_result = face_processor.detect(mp_img)
        hand_result = hand_processor.detect(mp_img)

        current_label = None
        detected_events = []

        if face_result.face_landmarks:
            draw_face_landmarks(frame, face_result.face_landmarks[0])
        if hand_result.hand_landmarks:
            draw_hand_skeleton(frame, hand_result.hand_landmarks)

        if hand_result.hand_landmarks and is_victory_gesture(hand_result.hand_landmarks):
            detected_events.append(("V (Peace)", (0, 255, 255)))
            current_label = "V"

        if face_result.face_landmarks and face_result.face_blendshapes:
            face_lm = face_result.face_landmarks[0]
            blends = face_result.face_blendshapes[0]

            if current_label is None and hand_result.hand_landmarks and is_thinking_pose(face_lm, hand_result.hand_landmarks, blends):
                detected_events.append(("Thinking", (255, 200, 80)))
                current_label = "think"

            if current_label is None and is_spitting_pose(blends):
                detected_events.append(("Spit", (100, 200, 255)))
                current_label = "spit"

            if current_label is None and hand_result.hand_landmarks and is_silence_pose(face_lm, hand_result.hand_landmarks, blends):
                detected_events.append(("Silence", (180, 180, 255)))
                current_label = "silence"

        if hand_result.hand_landmarks and face_result.face_landmarks and current_label is None:
            if is_shock_pose(face_result.face_landmarks[0], hand_result.hand_landmarks):
                detected_events.append(("Shock", (0, 165, 255)))
                current_label = "shock"

        if current_label is not None:
            last_gesture_time = time.time()
        elif time.time() - last_gesture_time >= IDLE_TIMEOUT:
            current_label = "neutral"
            detected_events.append(("Neutral", (128, 128, 128)))

        if detected_events:
            render_status_bar(frame, detected_events)

        now = time.time()
        if current_label != current_reaction:
            if next_reaction != current_label:
                next_reaction = current_label
                last_switch_time = now
        if next_reaction is not None and next_reaction != current_reaction:
            if now - last_switch_time >= SWITCH_COOLDOWN:
                reaction_overlay.load_asset(next_reaction)
                current_reaction = next_reaction

        display_frame = reaction_overlay.get_display_frame()
        web_h, web_w = frame.shape[:2]
        dis_h, dis_w = display_frame.shape[:2]
        target_w = max(web_w, dis_w)
        if web_w != target_w:
            frame = cv2.resize(frame, (target_w, web_h))
        if dis_w != target_w:
            display_frame = cv2.resize(display_frame, (target_w, dis_h))
        combined = np.vstack((frame, display_frame))

        cv2.putText(combined, "Press Q or Esc to exit", (10, combined.shape[0]-15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)

        cv2.imshow("Cam", combined)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break

    reaction_overlay.shutdown()
    webcam.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main_loop()