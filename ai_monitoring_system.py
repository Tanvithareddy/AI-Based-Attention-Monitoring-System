import cv2
import mediapipe as mp
import numpy as np
import collections
import time
import os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
from datetime import datetime

# ─────────────────────────────────────────────
#  DESIGN TOKENS
# ─────────────────────────────────────────────
PALETTE = {
    "bg":           (15,  17,  22),    # near-black
    "panel":        (24,  28,  38),    # dark navy
    "border":       (40,  48,  65),    # subtle border
    "text":         (220, 230, 245),   # cool white
    "muted":        (120, 135, 160),   # muted text
    "attentive":    (50,  220, 130),   # emerald
    "distracted":   (0,   215, 255),   # yellow in BGR (255,215,0 RGB)
    "sleeping":     (0,    0,  220),   # red in BGR (220,0,0 RGB)
    "accent":       (90,  160, 255),   # sky-blue
    "highlight":    (255, 220,  90),   # gold
}

FONT       = cv2.FONT_HERSHEY_DUPLEX
FONT_SMALL = cv2.FONT_HERSHEY_SIMPLEX

STATE_COLORS = {
    "Attentive":  PALETTE["attentive"],
    "Distracted": PALETTE["distracted"],
    "Sleeping":   PALETTE["sleeping"],
}

STATE_ICONS = {
    "Attentive":  "●",
    "Distracted": "◆",
    "Sleeping":   "■",
}

# Matplotlib theme colours (RGB 0-1)
MP_BG        = tuple(v/255 for v in (12, 14, 20))
MP_PANEL     = tuple(v/255 for v in (22, 26, 38))
MP_ATTENTIVE = tuple(v/255 for v in PALETTE["attentive"])
MP_DISTRACT  = (1.0, 215/255, 0.0)   # yellow RGB
MP_SLEEP     = (220/255, 0.0, 0.0)   # red RGB
MP_ACCENT    = tuple(v/255 for v in PALETTE["accent"])
MP_TEXT      = tuple(v/255 for v in PALETTE["text"])
MP_MUTED     = tuple(v/255 for v in PALETTE["muted"])
MP_GOLD      = tuple(v/255 for v in PALETTE["highlight"])

# ─────────────────────────────────────────────
#  TERMINAL STYLES
# ─────────────────────────────────────────────
ANSI = {
    "reset":   "\033[0m",
    "bold":    "\033[1m",
    "dim":     "\033[2m",
    "green":   "\033[38;2;50;220;130m",
    "amber":   "\033[38;2;255;170;50m",
    "red":     "\033[38;2;255;65;85m",
    "blue":    "\033[38;2;90;160;255m",
    "gold":    "\033[38;2;255;220;90m",
    "muted":   "\033[38;2;120;135;160m",
    "white":   "\033[38;2;220;230;245m",
}

def ansi(text, *keys):
    prefix = "".join(ANSI[k] for k in keys)
    return f"{prefix}{text}{ANSI['reset']}"

# ─────────────────────────────────────────────
#  DRAWING HELPERS
# ─────────────────────────────────────────────
def draw_rounded_rect(img, pt1, pt2, color, radius=10, thickness=-1, alpha=0.55):
    """Semi-transparent rounded rectangle."""
    overlay = img.copy()
    x1, y1 = pt1
    x2, y2 = pt2
    r = radius
    cv2.rectangle(overlay, (x1 + r, y1), (x2 - r, y2), color, -1)
    cv2.rectangle(overlay, (x1, y1 + r), (x2, y2 - r), color, -1)
    cv2.circle(overlay, (x1 + r, y1 + r), r, color, -1)
    cv2.circle(overlay, (x2 - r, y1 + r), r, color, -1)
    cv2.circle(overlay, (x1 + r, y2 - r), r, color, -1)
    cv2.circle(overlay, (x2 - r, y2 - r), r, color, -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)


def draw_face_box(frame, x, y, w, h, state, person_id, ear):
    """Corner-bracket style bounding box with state badge."""
    color = STATE_COLORS.get(state, PALETTE["text"])
    thick = 2
    corner = 18  # corner length

    # Corner brackets (top-left, top-right, bottom-left, bottom-right)
    for dx, dy in [(0,0),(1,0),(0,1),(1,1)]:
        cx = x + dx*w
        cy = y + dy*h
        sx = 1 if dx == 0 else -1
        sy = 1 if dy == 0 else -1
        cv2.line(frame, (cx, cy), (cx + sx*corner, cy), color, thick)
        cv2.line(frame, (cx, cy), (cx, cy + sy*corner), color, thick)

    # Faint full border
    cv2.rectangle(frame, (x, y), (x+w, y+h), (*color[:3], 80), 1)

    # State badge
    label = f"ID {person_id}  {state}"
    badge_pad = 6
    (tw, th), _ = cv2.getTextSize(label, FONT_SMALL, 0.52, 1)
    bx1 = x
    by1 = max(0, y - th - badge_pad*2 - 2)
    bx2 = x + tw + badge_pad*2
    by2 = max(0, y - 2)
    draw_rounded_rect(frame, (bx1, by1), (bx2, by2), color, radius=6, alpha=0.75)
    cv2.putText(frame, label, (bx1 + badge_pad, by2 - badge_pad//2),
                FONT_SMALL, 0.52, (10, 12, 18), 1, cv2.LINE_AA)

    # EAR micro-bar (bottom-right corner of box)
    bar_w = 50
    bar_h = 5
    bx = x + w - bar_w - 4
    by_base = y + h + 8
    cv2.rectangle(frame, (bx, by_base), (bx + bar_w, by_base + bar_h), PALETTE["border"], -1)
    filled = int(min(ear / 0.35, 1.0) * bar_w)
    cv2.rectangle(frame, (bx, by_base), (bx + filled, by_base + bar_h), color, -1)


def draw_hud_panel(frame):
    """Top-left stats panel."""
    img_h, img_w = frame.shape[:2]
    panel_w, panel_h = 220, 130
    draw_rounded_rect(frame, (10, 10), (10 + panel_w, 10 + panel_h),
                      PALETTE["panel"], radius=10, alpha=0.70)
    # Accent top bar
    cv2.rectangle(frame, (10, 10), (10 + panel_w, 14), PALETTE["accent"], -1)
    return panel_w, panel_h


def draw_stats(frame, counts, panel_w):
    """Write counts inside the HUD panel."""
    ox, oy = 22, 30
    cv2.putText(frame, "AUDIENCE MONITOR", (ox, oy), FONT_SMALL, 0.42,
                PALETTE["accent"], 1, cv2.LINE_AA)
    oy += 22
    cv2.line(frame, (ox, oy), (ox + panel_w - 24, oy), PALETTE["border"], 1)
    oy += 14

    items = [
        (f"Total   {counts['total']:>3}", PALETTE["text"]),
        (f"Attend  {counts['attentive']:>3}", PALETTE["attentive"]),
        (f"Distr   {counts['distracted']:>3}", PALETTE["distracted"]),
        (f"Sleep   {counts['sleeping']:>3}", PALETTE["sleeping"]),
    ]
    for label, color in items:
        cv2.putText(frame, label, (ox, oy), FONT_SMALL, 0.52, color, 1, cv2.LINE_AA)
        oy += 22


def draw_attention_bar(frame, counts):
    """Horizontal attention bar at the bottom."""
    img_h, img_w = frame.shape[:2]
    if counts["total"] == 0:
        return

    pct = counts["attentive"] / counts["total"]
    bar_w = min(360, img_w - 40)
    bar_h = 10
    bx = (img_w - bar_w) // 2
    by = img_h - 40

    # Background track
    draw_rounded_rect(frame, (bx - 10, by - 28), (bx + bar_w + 10, by + bar_h + 14),
                      PALETTE["panel"], radius=10, alpha=0.72)

    # Determine color
    if pct >= 0.7:
        bar_color = PALETTE["attentive"]
        label_color = PALETTE["attentive"]
        status = "HIGH ATTENTION"
    elif pct >= 0.4:
        bar_color = PALETTE["distracted"]
        label_color = PALETTE["distracted"]
        status = "MODERATE"
    else:
        bar_color = PALETTE["sleeping"]
        label_color = PALETTE["sleeping"]
        status = "LOW ATTENTION"

    # Track
    cv2.rectangle(frame, (bx, by), (bx + bar_w, by + bar_h), PALETTE["border"], -1)
    # Filled
    filled = int(pct * bar_w)
    if filled > 0:
        cv2.rectangle(frame, (bx, by), (bx + filled, by + bar_h), bar_color, -1)

    # Label
    pct_text = f"{int(pct*100)}%  {status}"
    (tw, _), _ = cv2.getTextSize(pct_text, FONT_SMALL, 0.52, 1)
    cv2.putText(frame, pct_text, ((img_w - tw) // 2, by - 10),
                FONT_SMALL, 0.52, label_color, 1, cv2.LINE_AA)


def draw_live_avg(frame, live_pct):
    """Top-right live rolling average chip."""
    if live_pct is None:
        return
    img_h, img_w = frame.shape[:2]
    text = f"5s avg  {live_pct:.1f}%"
    (tw, th), _ = cv2.getTextSize(text, FONT_SMALL, 0.50, 1)
    px, py = img_w - tw - 24, 10
    draw_rounded_rect(frame, (px - 8, py), (px + tw + 8, py + th + 14),
                      PALETTE["panel"], radius=8, alpha=0.72)
    cv2.putText(frame, text, (px, py + th + 4), FONT_SMALL, 0.50,
                PALETTE["highlight"], 1, cv2.LINE_AA)


# ─────────────────────────────────────────────
#  CENTROID TRACKER  (logic unchanged)
# ─────────────────────────────────────────────
class CentroidTracker:
    def __init__(self, max_disappeared=5):
        self.objects = {}
        self.disappeared = {}
        self.next_id = 0
        self.max_disappeared = max_disappeared

    def register(self, centroid):
        self.objects[self.next_id] = {
            "centroid": centroid,
            "frames_closed": 0,
            "state_buffer": [],
            "stable_state": "Attentive"
        }
        self.disappeared[self.next_id] = 0
        self.next_id += 1

    def deregister(self, object_id):
        del self.objects[object_id]
        del self.disappeared[object_id]

    def update(self, rects):
        if len(rects) == 0:
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            return self.objects

        input_centroids = np.zeros((len(rects), 2), dtype="int")
        for i, (x, y, w, h) in enumerate(rects):
            input_centroids[i] = (int(x + w / 2.0), int(y + h / 2.0))

        if len(self.objects) == 0:
            for i in range(len(input_centroids)):
                self.register(input_centroids[i])
        else:
            object_ids = list(self.objects.keys())
            object_centroids = [obj["centroid"] for obj in self.objects.values()]
            D = np.linalg.norm(np.array(object_centroids)[:, np.newaxis] - input_centroids, axis=2)
            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]
            used_rows, used_cols = set(), set()

            for row, col in zip(rows, cols):
                if row in used_rows or col in used_cols:
                    continue
                if D[row, col] > 100:
                    continue
                object_id = object_ids[row]
                self.objects[object_id]["centroid"] = input_centroids[col]
                self.disappeared[object_id] = 0
                used_rows.add(row)
                used_cols.add(col)

            for row in set(range(D.shape[0])).difference(used_rows):
                object_id = object_ids[row]
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)

            for col in set(range(D.shape[1])).difference(used_cols):
                self.register(input_centroids[col])

        return self.objects


# ─────────────────────────────────────────────
#  FACE ANALYZER  (logic unchanged, UI upgraded)
# ─────────────────────────────────────────────
class FaceAnalyzer:
    def __init__(self, ear_threshold=0.22, consecutive_frames=20):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=5,
            refine_landmarks=True,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6
        )
        self.ear_threshold = ear_threshold
        self.consecutive_frames = consecutive_frames
        self.tracker = CentroidTracker(max_disappeared=10)
        self.saved_faces = {}
        self.saved_ids = set()

        self.face_3d = np.array([
            (0.0, 0.0, 0.0),
            (0.0, -330.0, -65.0),
            (-225.0, 170.0, -135.0),
            (225.0, 170.0, -135.0),
            (-150.0, -150.0, -125.0),
            (150.0, -150.0, -125.0)
        ], dtype=np.float64)

        self.pose_indices = [1, 152, 33, 263, 61, 291]
        self.left_eye_indices  = [33, 160, 158, 133, 153, 144]
        self.right_eye_indices = [362, 385, 387, 263, 373, 380]

    def _calc_ear(self, landmarks, indices):
        pts = [np.array(landmarks[i]) for i in indices]
        ear = (np.linalg.norm(pts[1]-pts[5]) + np.linalg.norm(pts[2]-pts[4])) / \
              (2.0 * np.linalg.norm(pts[0]-pts[3]) + 1e-6)
        return ear

    def process_frame(self, frame):
        img_h, img_w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)

        counts = {"attentive": 0, "distracted": 0, "sleeping": 0, "total": 0}
        person_states = {}
        rects, face_data = [], []

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                landmarks_2d = [(int(lm.x * img_w), int(lm.y * img_h))
                                for lm in face_landmarks.landmark]

                left_ear  = self._calc_ear(landmarks_2d, self.left_eye_indices)
                right_ear = self._calc_ear(landmarks_2d, self.right_eye_indices)
                avg_ear   = (left_ear + right_ear) / 2.0

                face_2d = np.array([landmarks_2d[i] for i in self.pose_indices], dtype=np.float64)
                focal_length = img_w
                camera_matrix = np.array([
                    [focal_length, 0, img_w/2],
                    [0, focal_length, img_h/2],
                    [0, 0, 1]
                ], dtype=np.float64)
                dist_coeffs = np.zeros((4, 1), dtype=np.float64)

                success, rotation_vec, translation_vec = cv2.solvePnP(
                    self.face_3d, face_2d, camera_matrix, dist_coeffs,
                    flags=cv2.SOLVEPNP_ITERATIVE
                )
                rmat, _ = cv2.Rodrigues(rotation_vec)
                angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
                pitch, yaw, roll = angles[0], angles[1], angles[2]
                if abs(yaw) < 15:
                    yaw = 0

                x_coords = [p[0] for p in landmarks_2d]
                y_coords = [p[1] for p in landmarks_2d]
                x_min = max(0, min(x_coords));  x_max = min(img_w, max(x_coords))
                y_min = max(0, min(y_coords));  y_max = min(img_h, max(y_coords))

                rect     = (x_min, y_min, x_max - x_min, y_max - y_min)
                centroid = (int(x_min + (x_max - x_min)/2), int(y_min + (y_max - y_min)/2))
                rects.append(rect)
                face_data.append({
                    "rect": rect, "ear": avg_ear,
                    "yaw": yaw, "centroid": centroid,
                    "landmarks": landmarks_2d
                })

        tracked_objects = self.tracker.update(rects)

        for object_id, info in tracked_objects.items():
            t_centroid = info["centroid"]
            if not face_data:
                continue

            distances  = [np.linalg.norm(np.array(t_centroid) - np.array(f["centroid"])) for f in face_data]
            min_idx    = np.argmin(distances)
            if distances[min_idx] > 50:
                continue

            matched_face = face_data[min_idx]

            # Save face crop once
            if object_id not in self.saved_ids:
                self.saved_ids.add(object_id)
                x, y, w, h = matched_face["rect"]
                c_x, c_y = max(0, x), max(0, y)
                c_w = min(img_w - c_x, w); c_h = min(img_h - c_y, h)
                if c_w > 0 and c_h > 0:
                    face_crop = frame[c_y:c_y+c_h, c_x:c_x+c_w]
                    if face_crop.size > 0:
                        face_dir = os.path.join("results", "faces")
                        os.makedirs(face_dir, exist_ok=True)
                        fp = os.path.join(face_dir, f"person_{object_id}.jpg")
                        cv2.imwrite(fp, face_crop)
                        self.saved_faces[object_id] = fp

            if matched_face["ear"] < self.ear_threshold:
                self.tracker.objects[object_id]["frames_closed"] += 1
            else:
                self.tracker.objects[object_id]["frames_closed"] = 0

            frames_closed = self.tracker.objects[object_id]["frames_closed"]
            ear_val = matched_face["ear"]
            yaw_val = matched_face["yaw"]

            if frames_closed >= self.consecutive_frames:
                raw_state = "Sleeping"
            elif abs(yaw_val) > 40:
                raw_state = "Distracted"
            elif 20 <= abs(yaw_val) <= 40:
                raw_state = "Distracted" if ear_val < self.ear_threshold + 0.03 else "Attentive"
            else:
                raw_state = "Attentive"

            buffer = self.tracker.objects[object_id]["state_buffer"]
            buffer.append(raw_state)
            if len(buffer) > 10:
                buffer.pop(0)

            stable_state = collections.Counter(buffer).most_common(1)[0][0]
            self.tracker.objects[object_id]["stable_state"] = stable_state
            state = stable_state
            person_states[object_id] = state

            if state == "Sleeping":      counts["sleeping"]   += 1
            elif state == "Distracted":  counts["distracted"] += 1
            else:                        counts["attentive"]  += 1
            counts["total"] += 1

            # ── Upgraded face box ──
            x, y, w, h = matched_face["rect"]
            draw_face_box(frame, x, y, w, h, state, object_id, ear_val)

        # ── HUD panels ──
        draw_hud_panel(frame)
        draw_stats(frame, counts, 220)
        draw_attention_bar(frame, counts)

        return frame, counts, person_states


# ─────────────────────────────────────────────
#  ANALYTICS LAYER  (logic unchanged)
# ─────────────────────────────────────────────
class AnalyticsLayer:
    def __init__(self, rolling_window_seconds=5.0):
        self.session_start_time = time.time()
        self.attention_history  = []
        self.rolling_history    = collections.deque()
        self.rolling_window_seconds = rolling_window_seconds
        self.person_data        = {}
        self.distraction_events = []
        self.current_distraction_start = None

    def update(self, counts, person_states=None):
        if person_states is None:
            person_states = {}

        for pid, state in person_states.items():
            if pid not in self.person_data:
                self.person_data[pid] = {"total_frames": 0,
                                          "attentive_frames": 0,
                                          "distracted_sleeping_frames": 0}
            self.person_data[pid]["total_frames"] += 1
            if state in ("Sleeping", "Distracted"):
                self.person_data[pid]["distracted_sleeping_frames"] += 1
            else:
                self.person_data[pid]["attentive_frames"] += 1

        if counts["total"] == 0:
            return None

        current_time    = time.time()
        frame_attention = counts["attentive"] / counts["total"]

        self.attention_history.append((current_time, frame_attention))
        self.rolling_history.append((current_time, frame_attention))

        while self.rolling_history and \
              current_time - self.rolling_history[0][0] > self.rolling_window_seconds:
            self.rolling_history.popleft()

        if self.rolling_history:
            live_attention_pct = (sum(v for _, v in self.rolling_history) /
                                  len(self.rolling_history)) * 100.0

            if live_attention_pct < 40.0:
                if self.current_distraction_start is None:
                    self.current_distraction_start = current_time
            else:
                if self.current_distraction_start is not None:
                    duration = current_time - self.current_distraction_start
                    if duration >= 3.0:
                        self.distraction_events.append({
                            "start":    self.current_distraction_start - self.session_start_time,
                            "end":      current_time - self.session_start_time,
                            "duration": duration
                        })
                    self.current_distraction_start = None

            return live_attention_pct
        return None

    def draw_live_stats(self, frame, live_attention_pct):
        draw_live_avg(frame, live_attention_pct)
        return frame

    def get_session_summary(self):
        session_end_time = time.time()
        total_duration   = session_end_time - self.session_start_time

        if not self.attention_history:
            return total_duration, None, None, None, None, None, None

        avg_session_attention   = (sum(v for _, v in self.attention_history) /
                                   len(self.attention_history)) * 100.0
        lowest_point            = min(self.attention_history, key=lambda x: x[1])
        lowest_attention        = lowest_point[1] * 100.0
        lowest_attention_time   = lowest_point[0] - self.session_start_time
        total_attentive_duration = total_duration * (avg_session_attention / 100.0)
        total_distracted_duration = total_duration - total_attentive_duration

        if self.current_distraction_start is not None:
            duration = session_end_time - self.current_distraction_start
            if duration >= 3.0:
                self.distraction_events.append({
                    "start":    self.current_distraction_start - self.session_start_time,
                    "end":      session_end_time - self.session_start_time,
                    "duration": duration
                })
            self.current_distraction_start = None

        total_distraction_event_duration = sum(e["duration"] for e in self.distraction_events)
        num_distraction_events           = len(self.distraction_events)

        engagement_score   = avg_session_attention
        event_count_penalty = num_distraction_events * 5.0
        duration_penalty    = (total_distraction_event_duration / total_duration) * 100.0 \
                              if total_duration > 0 else 0.0
        engagement_score    = max(0.0, min(100.0,
                                           engagement_score - event_count_penalty - duration_penalty))

        return (total_duration, avg_session_attention, lowest_attention,
                lowest_attention_time, total_attentive_duration,
                total_distracted_duration, engagement_score)

    def get_plotting_data(self):
        return {
            "timestamps_sec":  [t - self.session_start_time for t, _ in self.attention_history],
            "attention_scores": [v for _, v in self.attention_history]
        }


# ─────────────────────────────────────────────
#  MATPLOTLIB LIVE PLOT SETUP
# ─────────────────────────────────────────────
def setup_live_plot():
    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(8, 3.2), facecolor=MP_BG)
    fig.canvas.manager.set_window_title("Live Attention — Audience Monitor")
    ax.set_facecolor(MP_PANEL)
    ax.set_title("LIVE ATTENTION SCORE", color=MP_TEXT,
                 fontsize=11, fontweight="bold", pad=10, loc="left")
    ax.set_xlabel("Time (s)", color=MP_MUTED, fontsize=9)
    ax.set_ylabel("Score", color=MP_MUTED, fontsize=9)
    ax.set_ylim(-0.05, 1.05)
    ax.tick_params(colors=MP_MUTED, labelsize=8)
    for spine in ax.spines.values():
        spine.set_color(tuple(v*0.4 for v in MP_TEXT))
    ax.axhline(0.7, color=MP_ATTENTIVE, linewidth=0.7, linestyle="--", alpha=0.5)
    ax.axhline(0.4, color=MP_DISTRACT,  linewidth=0.7, linestyle="--", alpha=0.5)
    line, = ax.plot([], [], color=MP_ACCENT, linewidth=1.8, solid_capstyle="round")
    fill  = ax.fill_between([], [], color=MP_ACCENT, alpha=0.12)
    fig.tight_layout(pad=1.5)
    return fig, ax, line, fill


def update_live_plot(fig, ax, line, fill, p_data):
    xs = p_data["timestamps_sec"]
    ys = p_data["attention_scores"]
    if not xs:
        return None, None
    line.set_xdata(xs)
    line.set_ydata(ys)
    ax.set_xlim(0, max(5.0, xs[-1] + 1.0))
    # Redraw fill
    for coll in ax.collections:
        coll.remove()
    new_fill = ax.fill_between(xs, ys, color=MP_ACCENT, alpha=0.12)
    fig.canvas.draw()
    fig.canvas.flush_events()
    return new_fill


# ─────────────────────────────────────────────
#  POST-SESSION MATPLOTLIB REPORT
# ─────────────────────────────────────────────
def draw_session_report(analytics, analyzer, valid_persons, total_duration,
                        avg_session_attention, lowest_attention, lowest_att_time,
                        total_attentive, total_distracted, engagement_score,
                        ts_str, live_fig):
    plotting_data = analytics.get_plotting_data()
    xs = plotting_data["timestamps_sec"]
    ys = plotting_data["attention_scores"]

    num_persons = len(valid_persons)
    import math
    face_cols = min(4, max(1, num_persons))
    face_rows = max(1, math.ceil(num_persons / face_cols))

    # ── Figure layout ──
    fig = plt.figure(figsize=(14, 6 + face_rows * 3.6), facecolor=MP_BG)
    fig.canvas.manager.set_window_title("Session Report — Audience Monitor")

    outer = gridspec.GridSpec(2, 1, figure=fig, hspace=0.38,
                              top=0.91, bottom=0.05, left=0.05, right=0.97)

    # Top half: attention graph + summary cards
    top_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0],
                                              wspace=0.32, width_ratios=[2.4, 1])

    # Bottom half: per-person faces
    bottom_gs = gridspec.GridSpecFromSubplotSpec(face_rows, face_cols,
                                                 subplot_spec=outer[1],
                                                 hspace=0.55, wspace=0.28)

    # ── Title ──
    fig.text(0.5, 0.965, "SESSION REPORT", ha="center", va="top",
             color=MP_TEXT, fontsize=16, fontweight="bold",
             fontfamily="monospace")
    fig.text(0.5, 0.945, f"Generated  {datetime.now().strftime('%Y-%m-%d  %H:%M:%S')}",
             ha="center", va="top", color=MP_MUTED, fontsize=8.5)

    # ─ Attention graph ─
    ax_graph = fig.add_subplot(top_gs[0])
    ax_graph.set_facecolor(MP_PANEL)
    ax_graph.set_title("Attention Over Session", color=MP_TEXT,
                        fontsize=10, fontweight="bold", loc="left", pad=8)
    ax_graph.set_xlabel("Time (s)", color=MP_MUTED, fontsize=8)
    ax_graph.set_ylabel("Attention", color=MP_MUTED, fontsize=8)
    ax_graph.set_ylim(-0.05, 1.10)
    ax_graph.tick_params(colors=MP_MUTED, labelsize=7.5)
    for spine in ax_graph.spines.values():
        spine.set_color(tuple(v*0.35 for v in MP_TEXT))

    if xs:
        # Colour-coded segments
        colors_seg = [MP_ATTENTIVE if v >= 0.7 else
                      (MP_DISTRACT if v >= 0.4 else MP_SLEEP) for v in ys]
        for i in range(len(xs) - 1):
            ax_graph.fill_between(xs[i:i+2], ys[i:i+2],
                                  color=colors_seg[i], alpha=0.18)
        ax_graph.plot(xs, ys, color=MP_ACCENT, linewidth=1.6)
        ax_graph.axhline(0.7, color=MP_ATTENTIVE, linewidth=0.8,
                         linestyle="--", alpha=0.55)
        ax_graph.axhline(0.4, color=MP_DISTRACT,  linewidth=0.8,
                         linestyle="--", alpha=0.55)

        # Mark lowest point
        lx = lowest_att_time
        ly = lowest_attention / 100.0
        ax_graph.scatter([lx], [ly], color=MP_SLEEP, s=55, zorder=5)
        ax_graph.annotate(f"Low {lowest_attention:.0f}%",
                          xy=(lx, ly), xytext=(lx + 0.5, ly + 0.08),
                          color=MP_SLEEP, fontsize=7.5,
                          arrowprops=dict(arrowstyle="-", color=MP_SLEEP, lw=0.8))

        # Distraction bands
        for ev in analytics.distraction_events:
            ax_graph.axvspan(ev["start"], ev["end"],
                             color=MP_SLEEP, alpha=0.10)

        ax_graph.set_xlim(0, max(xs) + 0.5)

    # Legend
    patches = [
        mpatches.Patch(color=MP_ATTENTIVE, label="Attentive (≥70%)"),
        mpatches.Patch(color=MP_DISTRACT,  label="Moderate (40–70%)"),
        mpatches.Patch(color=MP_SLEEP,     label="Low (<40%)"),
    ]
    ax_graph.legend(handles=patches, loc="upper right",
                    fontsize=7, framealpha=0.2,
                    labelcolor=MP_TEXT, facecolor=MP_PANEL)

    # ─ Summary cards ─
    ax_cards = fig.add_subplot(top_gs[1])
    ax_cards.set_facecolor(MP_BG)
    ax_cards.axis("off")
    ax_cards.set_title("Key Metrics", color=MP_TEXT,
                        fontsize=10, fontweight="bold", loc="left", pad=8)

    metrics = [
        ("Duration",       f"{total_duration:.1f}s",           MP_TEXT),
        ("Avg Attention",  f"{avg_session_attention:.1f}%",    MP_ACCENT),
        ("Attentive",      f"{total_attentive:.1f}s",          MP_ATTENTIVE),
        ("Distracted",     f"{total_distracted:.1f}s",         MP_DISTRACT),
        ("Lowest Point",   f"{lowest_attention:.1f}%",         MP_SLEEP),
        ("Engagement",     f"{engagement_score:.1f}/100",      MP_GOLD),
        ("Peak Distracts", str(len(analytics.distraction_events)), MP_DISTRACT),
    ]

    card_h = 0.9 / len(metrics)
    for i, (label, value, color) in enumerate(metrics):
        y_pos = 0.95 - i * card_h
        rect = FancyBboxPatch((0.0, y_pos - card_h + 0.01), 1.0, card_h - 0.025,
                              boxstyle="round,pad=0.02",
                              facecolor=MP_PANEL, edgecolor=tuple(v*0.4 for v in color),
                              linewidth=0.8,
                              transform=ax_cards.transAxes, clip_on=False)
        ax_cards.add_patch(rect)
        ax_cards.text(0.06, y_pos - card_h/2 + 0.005, label,
                      transform=ax_cards.transAxes,
                      color=MP_MUTED, fontsize=8, va="center")
        ax_cards.text(0.96, y_pos - card_h/2 + 0.005, value,
                      transform=ax_cards.transAxes,
                      color=color, fontsize=10, fontweight="bold",
                      va="center", ha="right")

    # ─ Per-person faces ─
    for i, p in enumerate(valid_persons):
        row_i = i // face_cols
        col_i = i %  face_cols
        ax_face = fig.add_subplot(bottom_gs[row_i, col_i])
        ax_face.set_facecolor(MP_PANEL)

        # Image
        if p["img_path"] != "No image" and os.path.exists(p["img_path"]):
            img = cv2.imread(p["img_path"])
            if img is not None:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                h_img, w_img = img.shape[:2]
                ax_face.imshow(img, aspect="equal",
                               extent=[0, w_img, h_img, 0])
                ax_face.set_xlim(0, w_img)
                ax_face.set_ylim(h_img, 0)
            else:
                ax_face.text(0.5, 0.5, "Load error", ha="center",
                             va="center", color=MP_MUTED, fontsize=8)
        else:
            ax_face.text(0.5, 0.5, "No image", ha="center",
                         va="center", color=MP_MUTED, fontsize=8)

        ax_face.axis("off")

        # Colour border by attention level
        border_color = (MP_ATTENTIVE if p["att_pct"] >= 70 else
                        MP_DISTRACT  if p["att_pct"] >= 40 else MP_SLEEP)
        for spine in ax_face.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor(border_color)
            spine.set_linewidth(2.2)

        ax_face.set_title(
            f"ID {p['pid']}   {p['att_pct']:.0f}% attentive\n"
            f"✔ {p['att_time']:.0f}s   ✘ {p['dist_time']:.0f}s",
            color=MP_TEXT, fontsize=8, pad=5, loc="center"
        )

    # Hide unused face axes
    total_slots = face_rows * face_cols
    for j in range(num_persons, total_slots):
        row_j = j // face_cols
        col_j = j %  face_cols
        ax_empty = fig.add_subplot(bottom_gs[row_j, col_j])
        ax_empty.axis("off")

    return fig


# ─────────────────────────────────────────────
#  TERMINAL PRINT HELPERS
# ─────────────────────────────────────────────
def print_summary(analytics, avg_session_attention, lowest_attention,
                  lowest_att_time, total_attentive, total_distracted,
                  total_duration, engagement_score):

    lines = [
        "",
        "SESSION SUMMARY",
        "---------------",
        f"Total duration: {total_duration:.1f} seconds",
        f"Total attentive duration: {total_attentive:.1f} seconds",
        f"Total distracted duration: {total_distracted:.1f} seconds",
        f"Average attention: {avg_session_attention:.1f}%",
        f"Lowest attention point: {lowest_attention:.1f}% at {lowest_att_time:.1f}s",
        f"Engagement score: {engagement_score:.1f}/100"
    ]

    if analytics.distraction_events:
        lines.append("")
        lines.append("Distraction events:")
        for idx, ev in enumerate(analytics.distraction_events, 1):
            lines.append(f"  - Event {idx}: {ev['duration']:.1f}s ({ev['start']:.1f}s to {ev['end']:.1f}s)")

    lines.append("")

    for line in lines:
        print(line)

    return lines


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────
def main():
    cap      = cv2.VideoCapture(1)
    analyzer = FaceAnalyzer(ear_threshold=0.22, consecutive_frames=20)
    analytics = AnalyticsLayer(rolling_window_seconds=5.0)

    print(ansi("\n  AUDIENCE MONITOR", "blue", "bold") +
          ansi("  starting…", "muted"))
    print(ansi("  Press  Q  to end session\n", "muted"))

    plt.ion()
    fig_live, ax_live, line_live, fill_live = setup_live_plot()
    frame_count = 0

    try:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                print(ansi("  ✘  Webcam read failed.", "red"))
                break

            frame, counts, person_states = analyzer.process_frame(frame)
            live_pct = analytics.update(counts, person_states)
            frame    = analytics.draw_live_stats(frame, live_pct)

            cv2.imshow("Audience Monitor", frame)

            if cv2.getWindowProperty("Audience Monitor", cv2.WND_PROP_VISIBLE) < 1:
                break

            frame_count += 1
            if frame_count % 10 == 0:
                try:
                    p_data   = analytics.get_plotting_data()
                    fill_live = update_live_plot(fig_live, ax_live,
                                                 line_live, fill_live, p_data)
                except Exception:
                    break

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(ansi(f"\n  Session error: {e}", "red"))
    finally:
        cap.release()
        cv2.destroyAllWindows()
        plt.ioff()

        os.makedirs(os.path.join("results", "sessions"), exist_ok=True)
        os.makedirs(os.path.join("results", "graphs"),   exist_ok=True)
        ts_str = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

        # Save live attention graph
        try:
            graph_path = os.path.join("results", "graphs", f"graph_{ts_str}.png")
            fig_live.savefig(graph_path, facecolor=MP_BG, dpi=140)
            plt.close(fig_live)
            print(ansi(f"  ✔  Graph saved: {graph_path}", "green"))
        except Exception as e:
            print(ansi(f"  ✘  Could not save graph: {e}", "red"))

        # Session summary
        (total_duration, avg_session_attention, lowest_attention,
         lowest_att_time, total_attentive, total_distracted,
         engagement_score) = analytics.get_session_summary()

        summary_lines = []
        if avg_session_attention is not None:
            summary_lines = print_summary(
                analytics, avg_session_attention, lowest_attention,
                lowest_att_time, total_attentive, total_distracted,
                total_duration, engagement_score
            )

            # Per-person
            fps          = frame_count / total_duration if total_duration > 0 else 1.0
            valid_persons = []
            for pid, data in analytics.person_data.items():
                tot = data["total_frames"]
                if tot > 0:
                    att_pct  = (data["attentive_frames"] / tot) * 100
                    att_time = data["attentive_frames"] / fps
                    dist_time = data["distracted_sleeping_frames"] / fps
                    face_img  = analyzer.saved_faces.get(pid, "No image")
                    valid_persons.append({
                        "pid": pid, "img_path": face_img,
                        "att_pct": att_pct,
                        "att_time": att_time, "dist_time": dist_time
                    })

            # Save txt summary
            try:
                summary_path = os.path.join("results", "sessions", f"session_{ts_str}.txt")
                with open(summary_path, "w", encoding="utf-8") as f:
                    f.write("\n".join(summary_lines))
                print(ansi(f"  ✔  Summary saved: {summary_path}", "green"))
            except Exception as e:
                print(ansi(f"  ✘  Could not save summary: {e}", "red"))

            # Post-session visual report
            if valid_persons:
                fig_report = draw_session_report(
                    analytics, analyzer, valid_persons,
                    total_duration, avg_session_attention,
                    lowest_attention, lowest_att_time,
                    total_attentive, total_distracted,
                    engagement_score, ts_str, fig_live
                )
                report_path = os.path.join("results", "graphs", f"report_{ts_str}.png")
                fig_report.savefig(report_path, facecolor=MP_BG, dpi=140,
                                   bbox_inches="tight")
                print(ansi(f"  ✔  Report saved: {report_path}", "green"))
                plt.show(block=True)
        else:
            print(ansi("  No faces tracked — no analytics to display.", "muted"))
            try:
                summary_path = os.path.join("results", "sessions", f"session_{ts_str}.txt")
                with open(summary_path, "w", encoding="utf-8") as f:
                    f.write("No valid faces tracked.")
            except Exception:
                pass


if __name__ == "__main__":
    main()