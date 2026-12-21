import os
import time
import math
from collections import deque
from typing import NamedTuple
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

# =====================================================================
# CẤU HÌNH MẶC ĐỊNH
# =====================================================================
DEFAULT_MODEL_PATH = "best.onnx"
DEFAULT_SAVE_DIR   = "violations"
DEFAULT_CONF       = 0.15
LOW_FPS_LIMIT = 10
RELATIVE_HEAD_DISTANCE = 0.18  # khoảng cách theo chiều rộng và chiều cao xe
RELATIVE_HEAD_GAP = 2          # cho phép mất một frame
DEFAULT_IMGSZ      = 640
DEFAULT_TRACKER    = "botsort.yaml"      # đổi về "bytetrack.yaml" nếu cần nhẹ hơn
ALLOWED_CLASS_NAMES = ["motobike", "helmet", "no-helmet"]

# --- Ghép đầu -> xe (mục 1) ---
MIN_HEAD_OVERLAP_RATIO = 0.60   # IoA tối thiểu (giao / diện tích đầu) để được xét
MAX_HEADS_PER_BIKE     = 4      # số đầu tối đa trên 1 xe (ràng buộc Hungarian)
MIN_PAIR_SCORE         = 0.45   # điểm ghép tối thiểu để chấp nhận 1 cặp
VERT_HARD_LIMIT        = 0.85   # tâm đầu nằm thấp hơn 85% chiều cao box xe -> loại
VERT_SOFT_LIMIT        = 0.50   # từ 50% trở xuống bắt đầu bị trừ điểm
LATERAL_SIGMA          = 0.80   # độ rộng gauss cho độ lệch ngang so với trục xe
HEAD_BIKE_H_RATIO      = 0.17   # tỷ lệ chiều cao đầu / chiều cao box xe thường gặp
SIZE_SIGMA             = 0.60   # độ rộng gauss (theo log tỷ lệ) cho điểm kích thước
AMBIGUITY_MARGIN       = 0.05   # chênh lệch top-1 / top-2 nhỏ hơn mức này -> "không chắc"
AMBIGUOUS_VOTE_WEIGHT  = 0.5    # phiếu của cặp "không chắc" bị giảm trọng số

# Trọng số các thành phần điểm. Thành phần nào không có dữ liệu sẽ bị bỏ và chuẩn hóa lại.
PAIR_WEIGHTS = {
    "ioa":    0.30,
    "lat":    0.25,
    "vert":   0.20,
    "size":   0.10,
    "motion": 0.30,
    "person": 0.30,   # chỉ dùng khi bật person_model_path
}

# --- Nhất quán chuyển động (mục 4) ---
MOTION_WINDOW      = 8      # số mẫu vị trí dùng để ước lượng vận tốc
MOTION_MIN_SAMPLES = 4
MOTION_TOL_RATIO   = 0.015  # dung sai vận tốc = 1.5% đường chéo box xe (tối thiểu MOTION_TOL_MIN px/frame)
MOTION_TOL_MIN     = 1.0

# --- Bỏ phiếu nhiều frame (mục 4) ---
VOTE_DECAY          = 0.95  # phiếu cũ giảm dần theo thời gian
VOTE_WINDOW         = 30    # số frame gần nhất dùng để xét nhãn helmet / no-helmet
MIN_CONFIRM_FRAMES  = 6     # số frame tối thiểu thấy đầu đó trước khi cảnh báo
MIN_NO_HELMET_RATIO = 0.45  # >= 55% số frame đầu bị gán nhãn no-helmet
MIN_STABLE_SHARE    = 0.7  # >= 70% phiếu cùng dồn về 1 ID xe
MIN_DRAW_SHARE      = 0.50  # ngưỡng thấp hơn, chỉ để vẽ / bám theo xe đã ghi nhận
ALERT_MEAN_CONF     = 0.4   # conf trung bình của no-helmet để phát cảnh báo (mục 6)
TRACK_TTL           = 90    # xóa trạng thái track không xuất hiện sau N frame

# --- Lớp trung gian "người" (mục 2) - tùy chọn ---
PERSON_CONF = 0.40

# --- Màu sắc (BGR) ---
COLOR_NEW_VIOLATOR      = (0, 0, 255)     # Đỏ  — vi phạm mới
COLOR_CAPTURED_VIOLATOR = (0, 255, 0)     # Xanh lá — đã ghi nhận, bám theo
COLOR_PENDING           = (0, 165, 255)   # Cam — nghi vấn, chưa đủ độ ổn định
DRAW_PENDING            = True


# =====================================================================
# HÀM HÌNH HỌC
# =====================================================================
def _area(b) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _intersection_area(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    return (x2 - x1) * (y2 - y1)


def head_ioa(head_box, bike_box) -> float:
    """IoA = diện tích giao / diện tích đầu."""
    return _intersection_area(head_box, bike_box) / max(1e-6, _area(head_box))


def is_head_inside_motobike(head_box, bike_box, min_ratio: float = MIN_HEAD_OVERLAP_RATIO) -> bool:
    """Giữ lại để tương thích code cũ."""
    return head_ioa(head_box, bike_box) >= min_ratio


def _center(b):
    return (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0


def _score_lateral(head_box, bike_box) -> float:
    """Tâm đầu càng gần trục dọc của xe càng cao điểm."""
    bw = max(1.0, bike_box[2] - bike_box[0])
    dx = abs(_center(head_box)[0] - _center(bike_box)[0]) / (bw / 2.0)
    return math.exp(-0.5 * (dx / LATERAL_SIGMA) ** 2)


def _relative_y(head_box, bike_box) -> float:
    bh = max(1.0, bike_box[3] - bike_box[1])
    return (_center(head_box)[1] - bike_box[1]) / bh


def _score_vertical(head_box, bike_box) -> float:
    """Đầu phải nằm ở phần trên của box xe; càng sát đáy càng bị trừ điểm."""
    ry = _relative_y(head_box, bike_box)
    if ry <= VERT_SOFT_LIMIT:
        return 1.0
    if ry >= VERT_HARD_LIMIT:
        return 0.0
    return (VERT_HARD_LIMIT - ry) / (VERT_HARD_LIMIT - VERT_SOFT_LIMIT)


def _score_size(head_box, bike_box) -> float:
    """Kích thước đầu / xe hợp lý theo phối cảnh (xe gần camera -> đầu to)."""
    hh = max(1e-3, head_box[3] - head_box[1])
    bh = max(1.0, bike_box[3] - bike_box[1])
    z = math.log((hh / bh) / HEAD_BIKE_H_RATIO) / SIZE_SIGMA
    return math.exp(-0.5 * z * z)


def _score_motion(v_head, v_bike, bike_box) -> Optional[float]:
    """Đầu và xe đang ngồi phải có vector vận tốc gần giống nhau."""
    if v_head is None or v_bike is None:
        return None
    diag = math.hypot(bike_box[2] - bike_box[0], bike_box[3] - bike_box[1])
    tol = max(MOTION_TOL_MIN, MOTION_TOL_RATIO * diag)
    diff = math.hypot(v_head[0] - v_bike[0], v_head[1] - v_bike[1])
    return math.exp(-0.5 * (diff / tol) ** 2)


def pair_score(head_box, bike_box, v_head=None, v_bike=None, person_support=None) -> float:
    """
    Điểm ghép (đầu, xe) trong [0, 1]. Trả 0 nếu vi phạm điều kiện cứng.
    person_support: 1.0 / 0.0 nếu có lớp 'người' xác nhận, None nếu không dùng.
    """
    ioa = head_ioa(head_box, bike_box)
    if ioa < MIN_HEAD_OVERLAP_RATIO:
        return 0.0
    if _relative_y(head_box, bike_box) >= VERT_HARD_LIMIT:
        return 0.0

    terms = {
        "ioa":  ioa,
        "lat":  _score_lateral(head_box, bike_box),
        "vert": _score_vertical(head_box, bike_box),
        "size": _score_size(head_box, bike_box),
    }
    m = _score_motion(v_head, v_bike, bike_box)
    if m is not None:
        terms["motion"] = m
    if person_support is not None:
        terms["person"] = person_support

    total_w = sum(PAIR_WEIGHTS[k] for k in terms)
    return sum(PAIR_WEIGHTS[k] * v for k, v in terms.items()) / total_w


# =====================================================================
# HÀM VẼ / LƯU ẢNH
# =====================================================================
def draw_box(img, box, label: str, color: tuple):
    # Vẽ Bounding Box + nhãn, tự co giãn theo độ phân giải. Trả về img đã vẽ (in-place).
    h_img, w_img = img.shape[:2]
    font_scale = max(0.4, min(w_img, h_img) / 1000.0)
    thickness  = max(1, int(min(w_img, h_img) / 400.0))
    box_thick  = max(2, int(min(w_img, h_img) / 350.0))

    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, box_thick)

    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    x1 = max(0, min(x1, w_img - tw - 6))
    bg_y1 = max(0, y1 - th - 10)
    bg_y2 = max(th + 10, y1)
    cv2.rectangle(img, (x1, bg_y1), (x1 + tw + 6, bg_y2), color, -1)
    cv2.putText(img, label, (x1 + 3, bg_y2 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness)
    return img


def _make_timestamp() -> str:
    # Tạo timestamp không trùng lặp (đến millisecond).
    return time.strftime("%Y%m%d-%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"


def _save_pair(raw_img, detail_img, bike_id: int, timestamp: str, save_dir: str) -> dict:
    # Lưu cặp ảnh bằng chứng (ảnh gốc + ảnh khoanh vùng). Trả về dict đường dẫn 2 file.
    try:
        fs_path = os.path.join(save_dir, f"{timestamp}_raw_ID{bike_id}.jpg")
        dt_path = os.path.join(save_dir, f"{timestamp}_annotated_ID{bike_id}.jpg")
        ok_raw = cv2.imwrite(fs_path, raw_img)
        ok_det = cv2.imwrite(dt_path, detail_img)
        if not (ok_raw and ok_det):
            raise IOError("cv2.imwrite trả về False — kiểm tra đường dẫn hoặc dung lượng ổ đĩa.")
        return {"raw": fs_path, "annotated": dt_path}
    except Exception as e:
        print(f"[ERROR] Lưu ảnh vi phạm thất bại (ID {bike_id}): {e}")
        return {}


# =====================================================================
# TRẠNG THÁI THEO TỪNG TRACK ĐẦU
# =====================================================================
# Chỉ nối các đoạn track ngắn, không trùng thời gian.
RELINK_GAP = 30
RELINK_SIMILARITY = 0.60


class _BikeSample(NamedTuple):
    frame: int
    center: tuple
    height: int
    image: np.ndarray


class _HeadState:
    """Lưu phiếu bầu 'đầu này thuộc xe ID nào' và lịch sử nhãn helmet / no-helmet."""
    __slots__ = ("votes", "cls_hist", "last_seen")

    def __init__(self):
        self.votes: dict = {}                          # bike_id -> điểm tích lũy (có decay)
        self.cls_hist = deque(maxlen=VOTE_WINDOW)      # (is_no_helmet, conf)
        self.last_seen: int = 0


# =====================================================================
# HelmetViolationDetector
# =====================================================================
class HelmetViolationDetector:
    """
    Logic nhận diện vi phạm.
    Luồng xử lý mỗi frame:
      1. detect + track (xe, mũ, đầu không mũ)
      2. [tùy chọn] detect 'người' bằng model COCO để hỗ trợ ghép đầu -> người -> xe
      3. chấm điểm mọi cặp (đầu, xe) và ghép toàn cục bằng Hungarian
      4. bỏ phiếu theo track đầu qua nhiều frame -> chọn xe ổn định nhất
      5. chỉ phát cảnh báo khi cặp (đầu, xe) ổn định và nhãn no-helmet nhất quán
    """

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL_PATH,
        save_dir: str = DEFAULT_SAVE_DIR,
        conf: float = DEFAULT_CONF,
        imgsz: int = DEFAULT_IMGSZ,
        on_violation=None,
        tracker: str = DEFAULT_TRACKER,
        person_model_path: Optional[str] = None,   # vd "yolo26n.pt" (COCO). None = tắt
    ):
        self.save_dir = save_dir
        self.conf = conf
        self.imgsz = imgsz
        self.tracker = tracker
        self.on_violation = on_violation  # hook cho web backend
        os.makedirs(save_dir, exist_ok=True)

        print(f"[Detector] Đang tải model: {model_path}")
        self.model = YOLO(model_path)
        # Đăng ký trước lần track đầu tiên để lấy box sau NMS trước khi tracker lọc.
        self.model.add_callback("on_predict_postprocess_end", self._keep_raw_heads)

        self.person_model = None
        if person_model_path:
            print(f"[Detector] Đang tải model người: {person_model_path}")
            self.person_model = YOLO(person_model_path)

        # Lọc chỉ các class cần thiết
        self.target_class_ids = [
            cid for cid, name in self.model.names.items()
            if name in ALLOWED_CLASS_NAMES
        ]

        # Trạng thái — reset mỗi lần process_video() được gọi
        self._captured_ids: set = set()
        self.total_violators: int = 0
        self._reset_state()

        # ThreadPool dùng chung — tránh tạo quá nhiều thread
        self._executor = ThreadPoolExecutor(max_workers=4)
        print(f"[Detector] Khởi động xong. Class IDs: {self.target_class_ids}")

    def _reset_state(self):
        self._frame_idx: int = 0
        self._relative_mode = False
        self._raw_boxes = None
        self._relative_tracks = {}
        self._next_head_id = -1
        self._captured_heads = set()
        self._bike_samples = {}
        self._first_seen = {}
        self._evidence = deque(maxlen=MIN_CONFIRM_FRAMES)
        self._head_states: dict = {}     # head_track_id -> _HeadState
        self._bike_motion: dict = {}     # bike_id -> deque[(frame, cx, cy)]
        self._head_motion: dict = {}     # head_id -> deque[(frame, cx, cy)]

    # -----------------------------------------------------------------
    # API chính: xử lý 1 video
    # -----------------------------------------------------------------
    def process_video(self, video_path: str, display: bool = False, on_frame=None):
        # Reset trạng thái cho mỗi video mới
        self._captured_ids.clear()
        self.total_violators = 0
        self._reset_state()

        # persist=True chỉ áp dụng trong cùng một video.
        for tracker in getattr(self.model.predictor, "trackers", []):
            tracker.reset()
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"[ERROR] Không thể mở video: {video_path}")
            return

        # Chỉ gửi 1 frame mỗi STREAM_EVERY frame xử lý để tránh quá tải băng thông
        fps = cap.get(cv2.CAP_PROP_FPS)
        self._relative_mode = 0 < fps < LOW_FPS_LIMIT
        STREAM_EVERY = 2
        frame_count = 0

        print(f"[Detector] Bắt đầu xử lý: {video_path}")
        if display:
            print("[Detector] Bấm 'q' trên cửa sổ video để dừng.")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("[Detector] Đã đọc hết video.")
                break

            frame_count += 1
            raw_frame = frame           # Ảnh gốc - lưu bằng chứng, không vẽ
            live_frame = frame.copy()   # Ảnh hiển thị - có vẽ bounding box

            live_frame = self._process_frame(raw_frame, live_frame)

            if on_frame and (frame_count % STREAM_EVERY == 0):
                ok, buffer = cv2.imencode(".jpg", live_frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
                if ok:
                    on_frame(buffer.tobytes())

            if display:
                cv2.imshow("Traffic Hệ thống xử lý vi phạm quy định đội mũ bảo hiểm", live_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("[Detector] Người dùng yêu cầu dừng.")
                    break

        self._evidence.clear()
        cap.release()
        if display:
            cv2.destroyAllWindows()
        print(f"[Detector] Hoàn tất! Tổng vi phạm: {self.total_violators}")

    # -----------------------------------------------------------------
    # Xử lý từng frame: chỉ làm phần gọi model, logic nằm ở _process_detections
    # -----------------------------------------------------------------
    def _keep_raw_heads(self, predictor):
        if self._relative_mode:
            self._raw_boxes = predictor.results[0].boxes.data.cpu().numpy().copy()

    def _process_frame(self, raw_frame, live_frame):
        """Chạy inference + tracking trên 1 frame, cập nhật live_frame."""
        self._raw_boxes = None
        results = self.model.track(
            source=raw_frame,
            conf=self.conf,
            imgsz=self.imgsz,
            classes=self.target_class_ids,
            tracker=self.tracker,
            persist=True,
            verbose=False,
        )

        motobikes, helmets, no_helmets = [], [], []
        names = results[0].names
        boxes = results[0].boxes
        if boxes is not None and len(boxes) > 0:
            clss = boxes.cls.cpu().numpy().astype(int)
            confs = boxes.conf.cpu().numpy()
            xyxys = boxes.xyxy.cpu().numpy()
            track_ids = (
                [int(x) for x in boxes.id.cpu().numpy()]
                if boxes.id is not None
                else [None] * len(clss)
            )
            for xyxy, conf, cls_id, tid in zip(xyxys, confs, clss, track_ids):
                name = names[cls_id]
                obj = {"xyxy": xyxy, "conf": float(conf), "id": tid, "class": name}
                if name == "motobike":
                    motobikes.append(obj)
                elif name == "helmet":
                    helmets.append(obj)
                elif name == "no-helmet":
                    no_helmets.append(obj)

        if self._relative_mode and self._raw_boxes is not None:
            helmets, no_helmets = [], []
            for row in self._raw_boxes:
                name = names[int(row[-1])]
                if name in ("helmet", "no-helmet"):
                    group = helmets if name == "helmet" else no_helmets
                    group.append({"xyxy": row[:4], "conf": float(row[-2]), "id": None, "class": name})

        persons = self._detect_persons(raw_frame)
        return self._process_detections(motobikes, helmets, no_helmets, persons, raw_frame, live_frame)

    def _detect_persons(self, raw_frame):
        """Trả về list box [x1,y1,x2,y2] của người (COCO class 0). Rỗng nếu tắt."""
        if self.person_model is None:
            return []
        res = self.person_model.predict(
            source=raw_frame, classes=[0], conf=PERSON_CONF,
            imgsz=self.imgsz, verbose=False,
        )
        b = res[0].boxes
        if b is None or len(b) == 0:
            return []
        return [tuple(x) for x in b.xyxy.cpu().numpy()]

    # -----------------------------------------------------------------
    # Lõi: ghép đầu - xe + bỏ phiếu + quyết định vi phạm
    # -----------------------------------------------------------------
    def _process_detections(self, motobikes, helmets, no_helmets, persons, raw_frame, live_frame):
        self._frame_idx += 1

        bikes = [b for b in motobikes if b["id"] is not None]
        heads = [dict(h, is_nh=False) for h in helmets] + [dict(h, is_nh=True) for h in no_helmets]

        for bike in bikes:
            self._first_seen.setdefault(bike["id"], self._frame_idx)
        self._update_motion(bikes, heads)
        assignment = self._assign_heads(heads, bikes, persons)   # i -> (bike_idx, weight)
        if self._relative_mode:
            self._track_relative_heads(heads, bikes, assignment)
        self._update_votes(heads, bikes, assignment)

        # Gom các đầu về xe "ổn định nhất" theo phiếu nhiều frame
        visible_bike_ids = {b["id"] for b in bikes}
        assigned = {b["id"]: [] for b in bikes}
        candidates = {}
        for i, h in enumerate(heads):
            if h["id"] is None:
                continue
            st = self._head_states.get(h["id"])
            if st is None:
                continue
            bike_id, share = self._stable_bike(st, visible_bike_ids)
            if bike_id is not None and share >= MIN_DRAW_SHARE:
                # Chỉ lưu bằng chứng khi ghép hiện tại khớp với lịch sử.
                if i not in assignment or bikes[assignment[i][0]]["id"] != bike_id:
                    continue
                assigned[bike_id].append((h, st, share))
                if h["is_nh"] and bike_id not in self._captured_ids:
                    bike = bikes[assignment[i][0]]
                    candidates[bike_id, h["id"]] = (h["conf"], bike["xyxy"], h["xyxy"])

        # OpenCV trả ảnh mới mỗi lần đọc. Chỉ giữ một tham chiếu cho mọi xe cùng frame.
        self._evidence.append((raw_frame if candidates else None, candidates))

        for mb in bikes:
            if mb["id"] in self._captured_ids or any(h["is_nh"] for h, _, _ in assigned[mb["id"]]):
                self._remember_bike(mb, raw_frame)

        for mb in bikes:
            live_frame = self._handle_motobike(mb, assigned[mb["id"]], raw_frame, live_frame)

        self._purge_stale()
        return live_frame

    # ---------- Chuyển động ----------
    def _update_motion(self, bikes, heads):
        for obj in bikes:
            self._push_motion(self._bike_motion, obj["id"], obj["xyxy"])
        for obj in heads:
            if obj["id"] is not None:
                self._push_motion(self._head_motion, obj["id"], obj["xyxy"])

    def _push_motion(self, store: dict, key, xyxy):
        dq = store.get(key)
        if dq is None:
            dq = store[key] = deque(maxlen=MOTION_WINDOW)
        cx, cy = _center(xyxy)
        dq.append((self._frame_idx, cx, cy))

    @staticmethod
    def _velocity(store: dict, key):
        """Vận tốc trung bình (px/frame). None nếu chưa đủ mẫu."""
        if key is None:
            return None
        dq = store.get(key)
        if dq is None or len(dq) < MOTION_MIN_SAMPLES:
            return None
        f0, x0, y0 = dq[0]
        f1, x1, y1 = dq[-1]
        dt = max(1, f1 - f0)
        return (x1 - x0) / dt, (y1 - y0) / dt

    # ---------- Lớp 'người' (tùy chọn) ----------
    def _person_support(self, heads, bikes, persons):
        """Với mỗi đầu trả về chỉ số xe mà 'người' của đầu đó ngồi trên, hoặc None."""
        out = [None] * len(heads)
        if not persons:
            return out

        # người -> xe: IoA của nửa dưới người với box xe, kèm độ lệch ngang
        person_bike = []
        for p in persons:
            lower = (p[0], (p[1] + p[3]) / 2.0, p[2], p[3])
            best, best_s = None, 0.0
            for j, b in enumerate(bikes):
                ioa = _intersection_area(lower, b["xyxy"]) / max(1e-6, _area(lower))
                if ioa < 0.5:
                    continue
                s = ioa * _score_lateral(lower, b["xyxy"])
                if s > best_s:
                    best, best_s = j, s
            person_bike.append(best)

        # đầu -> người: tâm đầu nằm trong ~40% phía trên của box người
        for i, h in enumerate(heads):
            hcx, hcy = _center(h["xyxy"])
            best_p, best_d = None, None
            for k, p in enumerate(persons):
                ph = max(1.0, p[3] - p[1])
                if p[0] <= hcx <= p[2] and (p[1] - 0.1 * ph) <= hcy <= (p[1] + 0.4 * ph):
                    d = abs(hcx - (p[0] + p[2]) / 2.0)
                    if best_d is None or d < best_d:
                        best_p, best_d = k, d
            if best_p is not None:
                out[i] = person_bike[best_p]
        return out

    # ---------- Ghép toàn cục bằng Hungarian ----------
    def _assign_heads(self, heads, bikes, persons):
        H, B = len(heads), len(bikes)
        if H == 0 or B == 0:
            return {}

        person_bike = self._person_support(heads, bikes, persons)
        bike_vel = [self._velocity(self._bike_motion, b["id"]) for b in bikes]

        S = np.zeros((H, B), dtype=np.float64)
        for i, h in enumerate(heads):
            vh = self._velocity(self._head_motion, h["id"])
            for j, b in enumerate(bikes):
                ps = None if person_bike[i] is None else float(person_bike[i] == j)
                S[i, j] = pair_score(h["xyxy"], b["xyxy"], vh, bike_vel[j], ps)

        # Mỗi xe nhân bản MAX_HEADS_PER_BIKE cột -> 1 xe nhận tối đa N đầu, 1 đầu chỉ thuộc 1 xe
        col_bike = np.repeat(np.arange(B), MAX_HEADS_PER_BIKE)
        score_ext = S[:, col_bike]
        cost = -score_ext
        cost[score_ext < MIN_PAIR_SCORE] = 1e6
        rows, cols = linear_sum_assignment(cost)

        assignment = {}
        for r, c in zip(rows, cols):
            if cost[r, c] >= 1e6:
                continue
            j = int(col_bike[c])
            # Đánh dấu "không chắc" nếu xe tốt thứ 2 có điểm gần bằng
            row_sorted = np.sort(S[r])[::-1]
            ambiguous = B > 1 and row_sorted[1] > 0 and (row_sorted[0] - row_sorted[1]) < AMBIGUITY_MARGIN
            if self._relative_mode and (ambiguous or S[r, j] < row_sorted[0]):
                continue
            weight = S[r, j] * (AMBIGUOUS_VOTE_WEIGHT if ambiguous else 1.0)
            assignment[r] = (j, float(weight))
        return assignment

    def _track_relative_heads(self, heads, bikes, assignment):
        """Bám người theo vị trí trên xe, giữ ID khi nhãn mũ thay đổi."""
        now = self._frame_idx
        groups = {}
        for i, (j, _) in assignment.items():
            bike = bikes[j]
            x, y, right, bottom = bike["xyxy"]
            cx, cy = _center(heads[i]["xyxy"])
            pos = ((cx - x) / max(1, right - x), (cy - y) / max(1, bottom - y))
            groups.setdefault(bike["id"], {})[i] = pos

        for bid, pool in list(self._relative_tracks.items()):
            for hid, (last, _) in list(pool.items()):
                if now - last > RELATIVE_HEAD_GAP:
                    del pool[hid]
            if not pool:
                del self._relative_tracks[bid]

        for bid, positions in groups.items():
            pool = self._relative_tracks.setdefault(bid, {})
            indices, ids = list(positions), list(pool)
            matches = {}
            if ids:
                # Ghép một-một để hai người cùng xe không dùng chung ID.
                cost = np.array([[math.dist(positions[i], pool[hid][1]) for hid in ids]
                                 for i in indices])
                cost[cost > RELATIVE_HEAD_DISTANCE] = 1e6
                for r, c in zip(*linear_sum_assignment(cost)):
                    if cost[r, c] < 1e6:
                        matches[indices[r]] = ids[c]
            for i, pos in positions.items():
                if i not in matches:
                    matches[i] = self._next_head_id
                    self._next_head_id -= 1
                hid = matches[i]
                heads[i]["id"] = hid
                pool[hid] = (now, pos)

    # ---------- Bỏ phiếu theo track đầu ----------
    def _update_votes(self, heads, bikes, assignment):
        for i, h in enumerate(heads):
            hid = h["id"]
            if hid is None:
                continue   # chưa có ID thì chưa thể bỏ phiếu qua nhiều frame
            st = self._head_states.get(hid)
            if st is None:
                st = self._head_states[hid] = _HeadState()
            st.last_seen = self._frame_idx
            st.cls_hist.append((h["is_nh"], h["conf"]))

            # decay phiếu cũ
            st.votes = {k: v * VOTE_DECAY for k, v in st.votes.items() if v * VOTE_DECAY > 1e-3}

            if i in assignment:
                j, w = assignment[i]
                bid = bikes[j]["id"]
                st.votes[bid] = st.votes.get(bid, 0.0) + w

    @staticmethod
    def _stable_bike(st: _HeadState, visible_bike_ids: set):
        """Trả về (bike_id, tỷ lệ phiếu) của xe đang hiện diện có nhiều phiếu nhất."""
        total = sum(st.votes.values())
        if total <= 1e-6:
            return None, 0.0
        cands = {b: v for b, v in st.votes.items() if b in visible_bike_ids}
        if not cands:
            return None, 0.0
        best = max(cands, key=cands.get)
        return best, cands[best] / total

    @staticmethod
    def _is_confirmed(st: _HeadState, share: float):
        """Cặp (đầu, xe) đủ ổn định và nhãn no-helmet đủ nhất quán? Trả (ok, mean_conf)."""
        hist = st.cls_hist
        if len(hist) < MIN_CONFIRM_FRAMES or share < MIN_STABLE_SHARE:
            return False, 0.0
        nh_confs = [c for is_nh, c in hist if is_nh]
        if not nh_confs:
            return False, 0.0
        ratio = len(nh_confs) / len(hist)
        mean_conf = float(np.mean(nh_confs))
        return (ratio >= MIN_NO_HELMET_RATIO and mean_conf >= ALERT_MEAN_CONF), mean_conf

    def _remember_bike(self, bike, frame):
        x, y, right, bottom = (max(0, int(v)) for v in bike["xyxy"])
        crop = frame[y:bottom, x:right]
        if crop.size == 0:
            return
        thumb = cv2.resize(crop, (32, 32), interpolation=cv2.INTER_AREA)
        history = self._bike_samples.setdefault(bike["id"], deque(maxlen=RELINK_GAP))
        history.append(_BikeSample(self._frame_idx, _center(bike["xyxy"]), bottom-y, thumb))

    def _previous_capture(self, bike_id):
        """Kiểm tra quỹ đạo và màu sắc trước khi ghi nhận một ID xe mới."""
        current = self._bike_samples.get(bike_id)
        if not current:
            return None
        first = current[0]
        for old_id, history in self._bike_samples.items():
            if old_id not in self._captured_ids or len(history) < MOTION_MIN_SAMPLES:
                continue
            start, end = history[0], history[-1]
            gap = first.frame - end.frame
            if self._first_seen[bike_id] <= end.frame or not 0 < gap <= RELINK_GAP:
                continue
            if not 0.70 <= first.height / end.height <= 1.4:
                continue

            # Dùng quãng đường dài hơn cửa sổ ghép đầu vì video có frame lặp.
            origin = np.asarray(start.center)
            last = np.asarray(end.center)
            velocity = (last - origin) / max(1, end.frame - start.frame)
            error = np.linalg.norm(first.center - (last + velocity * gap))
            if error > 0.5 * end.height:
                continue
            displacement = np.subtract(current[-1].center, first.center)
            if np.dot(velocity, displacement) < 0:
                continue

            for new in list(current)[:3]:
                for old in reversed(history):
                    # Ảnh phẳng có thể cho hệ số tương quan giả bằng 1.
                    if max(cv2.meanStdDev(old.image)[1].flat) < 8:
                        continue
                    score = cv2.matchTemplate(new.image, old.image, cv2.TM_CCOEFF_NORMED)
                    if score.item() >= RELINK_SIMILARITY:
                        return old_id
        return None

    def _purge_stale(self):
        """Xóa trạng thái của track đã biến mất để tránh rò rỉ bộ nhớ."""
        limit = self._frame_idx - TRACK_TTL
        for k in [k for k, s in self._head_states.items() if s.last_seen < limit]:
            del self._head_states[k]
            self._captured_heads.discard(k)
        for bid in list(self._bike_samples):
            if self._frame_idx - self._bike_samples[bid][-1].frame > 2 * RELINK_GAP:
                del self._bike_samples[bid]
        for store in (self._bike_motion, self._head_motion):
            for k in [k for k, dq in store.items() if dq and dq[-1][0] < limit]:
                del store[k]
                if store is self._bike_motion:
                    self._first_seen.pop(k, None)

    # -----------------------------------------------------------------
    # Logic nghiệp vụ: xét vi phạm từng xe
    # -----------------------------------------------------------------
    def _handle_motobike(self, mb, assigned_items, raw_frame, live_frame):
        """assigned_items: list[(head_obj, head_state, vote_share)] đã ghép ổn định với xe này."""
        mb_id = mb["id"]
        mb_xyxy = mb["xyxy"]
        nh_items = [it for it in assigned_items if it[0]["is_nh"]]

        # --- Xe đã bị ghi nhận: chỉ vẽ màu xanh, bám theo ---
        if mb_id in self._captured_ids:
            draw_box(live_frame, mb_xyxy, f"motobike ID:{mb_id} (Captured)", COLOR_CAPTURED_VIOLATOR)
            for h, _, _ in nh_items:
                draw_box(live_frame, h["xyxy"], "No-Helmet", COLOR_CAPTURED_VIOLATOR)
            return live_frame

        # --- Xét vi phạm mới: cần ít nhất 1 đầu no-helmet đã được xác nhận ổn định ---
        confirmed = []
        for h, st, share in nh_items:
            ok, _ = self._is_confirmed(st, share)
            if ok and h["id"] not in self._captured_heads:
                confirmed.append(h)

        if not confirmed:
            if DRAW_PENDING:
                for h, _, _ in nh_items:
                    draw_box(live_frame, h["xyxy"], f"? ({h['conf']:.2f})", COLOR_PENDING)
            return live_frame

        previous = self._previous_capture(mb_id)
        if previous is not None:
            self._captured_ids.add(mb_id)
            self._captured_heads.update(h["id"] for h in confirmed)
            print(f"[Detector] Bỏ qua ID {mb_id} trùng với xe {previous}")
            return live_frame

        # Điểm trung bình chỉ dùng để xác nhận. Chọn ảnh theo điểm YOLO gốc.
        keys = [(mb_id, h["id"]) for h in confirmed]
        best_conf, bike_box, evidence, boxes = max(
            ((pairs[key][0], pairs[key][1], frame, pairs) for frame, pairs in reversed(self._evidence)
             for key in keys if key in pairs),
            key=lambda item: item[0],
        )
        # Đồng nhất với web hiển thị phần trăm có một chữ số thập phân.
        best_conf = round(float(best_conf), 3)
        detail_frame = evidence.copy()
        for key in keys:
            if key in boxes:
                head_box = boxes[key][2]
                x1, y1, x2, y2 = map(int, head_box)
                cv2.rectangle(detail_frame, (x1, y1), (x2, y2), COLOR_NEW_VIOLATOR, 2)
        draw_box(detail_frame, bike_box, f"ID:{mb_id} No-Helmet {best_conf:.1%}", COLOR_NEW_VIOLATOR)

        timestamp = _make_timestamp()
        saved = _save_pair(evidence, detail_frame, int(mb_id), timestamp, self.save_dir)
        if not saved:
            return live_frame
        self._captured_ids.add(mb_id)
        self._captured_heads.update(h["id"] for h in confirmed)
        self.total_violators += 1

        draw_box(live_frame, mb_xyxy, f"motobike ID:{mb_id}", COLOR_NEW_VIOLATOR)
        for h in confirmed:
            draw_box(live_frame, h["xyxy"], f"No-Helmet {h['conf']:.1%}", COLOR_NEW_VIOLATOR)

        if self.on_violation:
            try:
                self.on_violation(
                    bike_id=int(mb_id),
                    timestamp=timestamp,
                    confidence=float(best_conf),
                    paths=saved,
                )
            except Exception as e:
                print(f"[Detector] Lỗi on_violation callback: {e}")

        print(f"[{timestamp}] Vi phạm mới: ID {int(mb_id)} | "
              f"no-helmet={best_conf:.1%} | Tổng: {self.total_violators}")
        return live_frame

    # -----------------------------------------------------------------
    # Cleanup
    # -----------------------------------------------------------------
    def shutdown(self):
        """Dọn dẹp tài nguyên — gọi khi ứng dụng tắt."""
        self._executor.shutdown(wait=True)
        print("[Detector] Đã dọn dẹp ThreadPoolExecutor.")
