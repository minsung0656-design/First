import csv
import math
import os
import time
from datetime import date
from statistics import median

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

import pandas as pd
import matplotlib.pyplot as plt

# 설정값 (여기만 조정하면 됩니다)
# 모델 파일은 pose.py와 같은 폴더에 두세요.
POSE_MODEL_PATH = "pose_landmarker_lite.task"
FACE_MODEL_PATH = "face_landmarker.task"

# 카메라: 모니터 상단 중앙, 정면 촬영 기준
CAMERA_INDEX = 0
# 하루 기록
LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "posture_log.csv")
LOG_SAVE_INTERVAL = 30.0      # 이 간격(초)마다 파일에 저장
LOG_MAX_DT = 1.0              # 프레임 간격이 이보다 길면(절전, 멈춤 등) 그 구간은 1초만 센다
SHOW_VIDEO_AT_START = True    # 시작할 때 카메라 화면을 보여줄지 (V 키로 언제든 전환)
WINDOW_MAIN = "BlazePose - Posture Detection (Front Camera)"
WINDOW_PANEL = "Posture Monitor"
CAMERA_WIDTH = 640            # 해상도를 낮추면 처리 부하가 크게 줄어듦
CAMERA_HEIGHT = 480
FACE_EVERY_N = 2              # Face Landmarker 를 N 프레임마다 1번만 실행 (1 = 매 프레임)
CENTER_Y = 0.5                # 카메라 광축(화면 세로 중심). 원근 보정에 사용

# 보정(캘리브레이션)
CALIBRATION_DURATION = 5.0
CALIBRATION_MIN_SAMPLES = 30

# 랜드마크 신뢰도
VISIBILITY_THRESHOLD = 0.5

# 손 감지
HAND_FACE_THRESHOLD = 1.0
HAND_DETECT_DURATION = 0.3

# 자세 불량 판정 (기준 자세 대비)
FORWARD_THRESHOLD = 0.12          # 머리 전진: 어깨 대비 머리 크기 +12%
DROP_THRESHOLD = 0.12             # 목 길이 감소 (얼굴 접근 효과 보정값)
SHOULDER_TILT_THRESHOLD = 0.10
HEAD_TILT_THRESHOLD = 0.08
BODY_FORWARD_THRESHOLD = 0.08     # 상체 전진: 어깨 너비 +8%
SHOULDER_DROP_THRESHOLD = 0.15    # 어깨 처짐

BAD_DURATION = 3.0
GOOD_RECOVER_DURATION = 1.0
SMOOTHING_ALPHA = 0.3

# 키보드 보려고 고개 숙임: "눈이 보이지 않음" 기준 (Face Landmarker)
# 눈 가림 점수 = max(눈 깜빡임 평균, 눈 아래보기 평균)  (0~1)
# 얼굴이 아예 검출되지 않아도 "눈이 안 보이는 것"으로 취급
EYE_HIDDEN_ABS = 0.5              # 기준 자세 측정 전에 쓰는 절대 임계값
EYE_HIDDEN_DELTA = 0.3            # 기준 자세의 눈 점수보다 이만큼 높으면 눈이 가려진 것
EYE_SCORE_MAX_THRESHOLD = 0.95    # 임계값 상한
EYE_EMA_ALPHA = 0.4               # 눈 점수 부드럽게
# 안경 등으로 눈 신호가 불안정할 때를 위해 '머리 기울기(피치)'를 함께 사용
# (얼굴 전체의 방향을 보므로 눈이 가려져도 동작). 각 신호는 OR 로 결합됨.
USE_EYE_SCORE = True              # 눈 가림 점수 사용 (안경 때문에 오작동하면 False)
USE_HEAD_PITCH = True             # 머리 기울기 변화 사용
PITCH_DELTA_DEG = 20.0            # 기준 자세 대비 머리 기울기가 이 각도(도) 이상 변하면 시선 아래
PITCH_EMA_ALPHA = 0.4
FACE_MATCH_MAX_DIST = 0.6         # 포즈의 코와 얼굴 코의 거리가 (어깨 너비 x 이 값) 이내면 같은 사람
LOOK_DOWN_ON_DELAY = 0.4          # 손 감지 지연(0.3)보다 길게 유지
LOOK_DOWN_OFF_DELAY = 0.3
LOOK_DOWN_MAX_DURATION = 30.0     # 이 시간 이상 계속되면 BAD. None = 무제한
# True 로 두면, 눈이 가려진 상태에서도 상체 신호(상체 전진/어깨 처짐)가 있을 때는
# 정지하지 않고 BAD 판정으로 넘김. 독수리 타법 사용자는 False 권장.
SLOUCH_OVERRIDE_ENABLED = False
SLOUCH_HEAD_FORWARD_FACTOR = 1.5

# 여러 명 감지
MAX_POSES = 2
MULTI_MIN_RATIO = 0.4
MULTI_MIN_ABS_WIDTH = 0.08
MULTI_ON_DELAY = 0.5
MULTI_OFF_DELAY = 1.0

# 기지개
ARMS_WIDE_RATIO = 1.5
ELBOW_RAISE_MARGIN = 0.10
STRETCH_ON_DELAY = 0.2
STRETCH_OFF_DELAY = 1.5

# 아두이노 시리얼 (나중에 사용)
SERIAL_PORT = None            # 예: "COM3", "/dev/ttyACM0"
SERIAL_BAUD = 9600
STATE_CODES = {"GOOD": b"0\n", "BAD": b"1\n", "PAUSED": b"2\n"}

# Pose landmark indices
NOSE = 0
LEFT_EAR = 7
RIGHT_EAR = 8
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_PINKY = 17
RIGHT_PINKY = 18
LEFT_INDEX = 19
RIGHT_INDEX = 20

LEFT_HAND_POINTS = (LEFT_WRIST, LEFT_PINKY, LEFT_INDEX)
RIGHT_HAND_POINTS = (RIGHT_WRIST, RIGHT_PINKY, RIGHT_INDEX)

FACE_NOSE_TIP = 1  # Face Landmarker 코끝 인덱스

STATE_COLORS = {
    "CALIBRATING": (0, 255, 255),
    "GOOD": (0, 200, 0),
    "BAD": (0, 0, 255),
    "PAUSED": (0, 165, 255),
}

PAUSE_MESSAGES = {
    "MULTIPLE PEOPLE": "MULTIPLE PEOPLE - Measurement Paused",
    "STRETCHING": "STRETCHING - Measurement Paused",
    "HAND NEAR FACE": "HAND NEAR FACE - Measurement Paused",
    "LOOKING DOWN": "EYES HIDDEN (looking down) - Measurement Paused",
    "LOW VISIBILITY": "LOW VISIBILITY - Measurement Paused",
}

BODY_REASONS = ("BODY FORWARD", "SHOULDER DROP")


# 유틸 클래스/함수
class Debounce:
    """후보 값이 on_delay 이상 지속되면 True, off_delay 이상 사라지면 False."""

    def __init__(self, on_delay, off_delay):
        self.on_delay = on_delay
        self.off_delay = off_delay
        self.value = False
        self._since = None

    def update(self, candidate, now):
        if candidate == self.value:
            self._since = None
            return self.value
        if self._since is None:
            self._since = now
        delay = self.on_delay if candidate else self.off_delay
        if now - self._since >= delay:
            self.value = candidate
            self._since = None
        return self.value

    def reset(self):
        self.value = False
        self._since = None


def fmt_duration(sec):
    sec = int(sec)
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m"
    return f"{m}m{s:02d}s"


class DailyLog:
    """날짜별 자세 시간을 CSV 로 누적 기록.

    good_sec / bad_sec / paused_sec : 상태별 누적 시간(초)
    bad_events                      : BAD 로 들어간 횟수
    bad_min, bad_ratio_pct          : 보기 편하라고 계산해 넣는 열 (불러올 때는 무시)
      bad_ratio_pct = BAD / (GOOD + BAD) x 100  (일시정지 시간은 제외)
    보정(CALIBRATING) 시간은 기록하지 않는다.
    """

    FIELDS = ["date", "good_sec", "bad_sec", "paused_sec",
              "bad_events", "bad_min", "bad_ratio_pct"]
    STATE_KEYS = {"GOOD": "good_sec", "BAD": "bad_sec", "PAUSED": "paused_sec"}

    def __init__(self, path):
        self.path = path
        self.rows = {}
        self._load()
        self.today = date.today().strftime("%Y/%m/%d")
        self.row = self._row_for(self.today)
        self.last_t = None
        self.prev_state = None
        self.last_save = time.monotonic()

    def _row_for(self, day):
        return self.rows.setdefault(
            day,
            {"good_sec": 0.0, "bad_sec": 0.0, "paused_sec": 0.0, "bad_events": 0},
        )

    def _load(self):
        if not os.path.exists(self.path):
            return
        try:
            with open(self.path, newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    self.rows[r["date"]] = {
                        "good_sec": float(r.get("good_sec") or 0),
                        "bad_sec": float(r.get("bad_sec") or 0),
                        "paused_sec": float(r.get("paused_sec") or 0),
                        "bad_events": int(float(r.get("bad_events") or 0)),
                    }
        except (OSError, ValueError, KeyError, TypeError) as e:
            # 읽지 못한 파일을 덮어써서 잃지 않도록 옆으로 치워 둔다
            print(f"기록 파일을 읽지 못해 새로 시작합니다 ({e})")
            self.rows = {}
            try:
                os.replace(self.path, self.path + ".corrupt")
            except OSError:
                pass

    def update(self, state, now_t):
        today = date.today().strftime("%Y/%m/%d")
        if today != self.today:  # 자정이 지남
            self.save()
            self.today = today
            self.row = self._row_for(today)

        if self.last_t is not None:
            dt = min(max(now_t - self.last_t, 0.0), LOG_MAX_DT)
            key = self.STATE_KEYS.get(state)
            if key:
                self.row[key] += dt
        if state == "BAD" and self.prev_state != "BAD":
            self.row["bad_events"] += 1

        self.prev_state = state
        self.last_t = now_t

        if time.monotonic() - self.last_save >= LOG_SAVE_INTERVAL:
            self.save()

    def save(self):
        self.last_save = time.monotonic()
        tmp = self.path + ".tmp"
        try:
            with open(tmp, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(self.FIELDS)
                for day in sorted(self.rows):
                    r = self.rows[day]
                    watched = r["good_sec"] + r["bad_sec"]
                    ratio = 100.0 * r["bad_sec"] / watched if watched > 0 else 0.0
                    w.writerow([
                        day,
                        round(r["good_sec"], 1),
                        round(r["bad_sec"], 1),
                        round(r["paused_sec"], 1),
                        r["bad_events"],
                        round(r["bad_sec"] / 60.0, 2),
                        round(ratio, 1),
                    ])
            os.replace(tmp, self.path)
        except OSError as e:
            print(f"기록 저장 실패 (엑셀에서 기록 파일이 열려 있으면 닫아 주세요): {e}")

    def summary_text(self):
        r = self.row
        return (
            f"Today BAD {fmt_duration(r['bad_sec'])} ({r['bad_events']}x)"
            f"  GOOD {fmt_duration(r['good_sec'])}"
        )


def put_text(frame, text, position, color=(255, 255, 255),
             scale=0.55, thickness=2):
    cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thickness, cv2.LINE_AA)


def to_px(landmark, width, height):
    return int(landmark.x * width), int(landmark.y * height)


def compute_metrics(lm):
    """정면 카메라용 지표 (원본 정규화 좌표 포함, 원근 보정용).

    sw         : 어깨 너비
    ear_dx     : 두 귀 간격 (머리 크기)
    sh_mid_y   : 어깨 중점 y
    ear_mid_y  : 귀 중점 y
    ear_dist   : ear_dx / sw
    shoulder_t : 어깨 기울기 / 어깨 너비
    head_t     : 머리 기울기 / 어깨 너비
    """
    ls, rs = lm[LEFT_SHOULDER], lm[RIGHT_SHOULDER]
    le, re = lm[LEFT_EAR], lm[RIGHT_EAR]

    sw = abs(rs.x - ls.x)
    ear_dx = abs(re.x - le.x)
    if sw < 0.0001 or ear_dx < 0.0001:
        return None

    sh_mid_y = (ls.y + rs.y) / 2.0
    ear_mid_y = (le.y + re.y) / 2.0

    return {
        "sw": sw,
        "ear_dx": ear_dx,
        "sh_mid_y": sh_mid_y,
        "ear_mid_y": ear_mid_y,
        "ear_dist": ear_dx / sw,
        "shoulder_t": (ls.y - rs.y) / sw,
        "head_t": (le.y - re.y) / sw,
    }


def smooth_metrics(prev, new, alpha):
    if prev is None:
        return dict(new)
    return {k: alpha * new[k] + (1 - alpha) * prev[k] for k in new}


def evaluate_posture(m, b):
    """기준 자세(b)와 현재(m) 비교. 얼굴/몸이 카메라에 다가오는 원근 효과를 보정."""
    scale_head = m["ear_dx"] / b["ear_dx"]
    scale_body = m["sw"] / b["sw"]

    ear_y = CENTER_Y + (m["ear_mid_y"] - CENTER_Y) / scale_head
    sh_y = CENTER_Y + (m["sh_mid_y"] - CENTER_Y) / scale_body

    neck_now = (sh_y - ear_y) / b["sw"]
    neck_base = (b["sh_mid_y"] - b["ear_mid_y"]) / b["sw"]

    forward = m["ear_dist"] / b["ear_dist"] - 1.0
    drop = 1.0 - neck_now / neck_base if abs(neck_base) > 0.05 else 0.0
    sh_drop = (sh_y - b["sh_mid_y"]) / b["sw"]
    body_fwd = scale_body - 1.0
    sh_tilt = abs(m["shoulder_t"] - b["shoulder_t"])
    head_tilt = abs(m["head_t"] - b["head_t"])

    reasons = []
    if forward > FORWARD_THRESHOLD:
        reasons.append("HEAD FORWARD")
    if drop > DROP_THRESHOLD:
        reasons.append("NECK DROP")
    if body_fwd > BODY_FORWARD_THRESHOLD:
        reasons.append("BODY FORWARD")
    if sh_drop > SHOULDER_DROP_THRESHOLD:
        reasons.append("SHOULDER DROP")
    if sh_tilt > SHOULDER_TILT_THRESHOLD:
        reasons.append("SHOULDER TILT")
    if head_tilt > HEAD_TILT_THRESHOLD:
        reasons.append("HEAD TILT")

    deltas = {
        "forward": forward,
        "drop": drop,
        "body_fwd": body_fwd,
        "sh_drop": sh_drop,
        "sh_tilt": sh_tilt,
        "head_tilt": head_tilt,
    }
    return reasons, deltas


def slouch_reasons_while_looking_down(reasons, deltas):
    """눈이 가려진 상태에서도 '구부정함'이라고 볼 수 있는 상체 기반 사유만 추림."""
    result = [r for r in reasons if r in BODY_REASONS]
    if deltas["forward"] > FORWARD_THRESHOLD * SLOUCH_HEAD_FORWARD_FACTOR:
        result.append("HEAD FORWARD")
    return result


def eye_hidden_score(blendshapes):
    """눈 가림 점수: 눈 깜빡임/눈 아래보기 블렌드셰이프 중 큰 값 (0~1).

    위에서 내려다보는 카메라에서는 고개를 숙이면 눈꺼풀이 내려간 것처럼 보여
    이 값들이 함께 올라간다.
    """
    if not blendshapes:
        return 0.0
    scores = {c.category_name: c.score for c in blendshapes}
    blink = (scores.get("eyeBlinkLeft", 0.0) + scores.get("eyeBlinkRight", 0.0)) / 2.0
    down = (scores.get("eyeLookDownLeft", 0.0) + scores.get("eyeLookDownRight", 0.0)) / 2.0
    return max(blink, down)


def head_pitch_deg(face_result, idx):
    """Face Landmarker 의 얼굴 변환 행렬에서 머리 상하 기울기(도)를 계산.

    부호(위/아래)는 환경에 따라 달라질 수 있어서, 사용할 때는
    기준 자세와의 '변화량 절댓값'만 본다.
    """
    mats = face_result.facial_transformation_matrixes
    if not mats or idx >= len(mats):
        return None
    m = mats[idx]
    r21 = float(m[2][1])
    r11 = float(m[1][1])
    if abs(r21) < 1e-9 and abs(r11) < 1e-9:
        return None
    return math.degrees(math.atan2(r21, r11))


def pick_main_face(face_result, pose_nose, shoulder_w):
    """주 사용자(포즈의 코)와 가장 가까운 얼굴의 인덱스를 반환. 없으면 None."""
    best_idx = None
    best_dist = None
    for i, face in enumerate(face_result.face_landmarks):
        nose_tip = face[FACE_NOSE_TIP]
        d = math.hypot(nose_tip.x - pose_nose.x, nose_tip.y - pose_nose.y) / shoulder_w
        if best_dist is None or d < best_dist:
            best_idx, best_dist = i, d
    if best_idx is not None and best_dist <= FACE_MATCH_MAX_DIST:
        return best_idx
    return None


def min_hand_distance(lm, indices, shoulder_w):
    nose = lm[NOSE]
    best = 999.0
    for idx in indices:
        p = lm[idx]
        if p.visibility < VISIBILITY_THRESHOLD:
            continue
        d = ((p.x - nose.x) ** 2 + (p.y - nose.y) ** 2) ** 0.5 / shoulder_w
        best = min(best, d)
    return best


def is_stretching(lm, shoulder_w):
    sh_mid_x = (lm[LEFT_SHOULDER].x + lm[RIGHT_SHOULDER].x) / 2.0
    sh_mid_y = (lm[LEFT_SHOULDER].y + lm[RIGHT_SHOULDER].y) / 2.0
    ear_mid_y = (lm[LEFT_EAR].y + lm[RIGHT_EAR].y) / 2.0

    for idx in (LEFT_WRIST, RIGHT_WRIST):
        p = lm[idx]
        if p.visibility < VISIBILITY_THRESHOLD:
            continue
        if p.y < ear_mid_y:
            return True
        if (
            abs(p.x - sh_mid_x) / shoulder_w > ARMS_WIDE_RATIO
            and p.y < sh_mid_y + 0.5 * shoulder_w
        ):
            return True

    for idx in (LEFT_ELBOW, RIGHT_ELBOW):
        p = lm[idx]
        if p.visibility < VISIBILITY_THRESHOLD:
            continue
        if p.y < sh_mid_y - ELBOW_RAISE_MARGIN * shoulder_w:
            return True

    return False


def find_main_person(poses):
    widths = []
    for lm in poses:
        if (
            lm[LEFT_SHOULDER].visibility >= VISIBILITY_THRESHOLD
            and lm[RIGHT_SHOULDER].visibility >= VISIBILITY_THRESHOLD
        ):
            widths.append(abs(lm[RIGHT_SHOULDER].x - lm[LEFT_SHOULDER].x))
        else:
            widths.append(0.0)

    main_idx = max(range(len(poses)), key=lambda i: widths[i])
    main_w = widths[main_idx]

    others = []
    for i, w in enumerate(widths):
        if i == main_idx:
            continue
        if w >= max(MULTI_MIN_RATIO * main_w, MULTI_MIN_ABS_WIDTH):
            others.append(i)

    return main_idx, others


def draw_posture_guides(frame, lm, width, height, color):
    ls = to_px(lm[LEFT_SHOULDER], width, height)
    rs = to_px(lm[RIGHT_SHOULDER], width, height)
    le = to_px(lm[LEFT_EAR], width, height)
    re = to_px(lm[RIGHT_EAR], width, height)
    nose = to_px(lm[NOSE], width, height)
    sh_mid = ((ls[0] + rs[0]) // 2, (ls[1] + rs[1]) // 2)
    ear_mid = ((le[0] + re[0]) // 2, (le[1] + re[1]) // 2)

    cv2.line(frame, ls, rs, color, 2)           # 어깨선
    cv2.line(frame, le, re, color, 2)           # 귀선
    cv2.line(frame, sh_mid, ear_mid, color, 2)  # 목 길이

    for pt in (ls, rs, le, re, nose):
        cv2.circle(frame, pt, 5, (0, 255, 0), -1)

    for idx in LEFT_HAND_POINTS + RIGHT_HAND_POINTS:
        if lm[idx].visibility >= VISIBILITY_THRESHOLD:
            cv2.circle(frame, to_px(lm[idx], width, height),
                       6, (0, 255, 255), -1)


def draw_other_person(frame, lm, width, height):
    ls = to_px(lm[LEFT_SHOULDER], width, height)
    rs = to_px(lm[RIGHT_SHOULDER], width, height)
    cv2.line(frame, ls, rs, (0, 0, 255), 2)
    cv2.circle(frame, to_px(lm[NOSE], width, height), 6, (0, 0, 255), -1)


# 아두이노 시리얼 (선택)
serial_conn = None
if SERIAL_PORT:
    try:
        import serial  # pip install pyserial

        serial_conn = serial.Serial(SERIAL_PORT, SERIAL_BAUD, timeout=0.1)
        time.sleep(2.0)  # 아두이노 리셋 대기
        print(f"시리얼 연결 성공: {SERIAL_PORT}")
    except Exception as e:
        print(f"시리얼 연결 실패 (PC 단독 모드로 실행): {e}")
        serial_conn = None

last_sent_state = None
last_sent_time = 0.0
HEARTBEAT_INTERVAL = 1.0  # 상태가 안 바뀌어도 이 간격(초)마다 다시 전송


def send_state(state):
    """상태가 바뀌었거나 HEARTBEAT_INTERVAL 이 지나면 아두이노로 전송.

    아두이노는 일정 시간 신호가 없으면 스스로 꺼지므로,
    PC 프로그램이 멈춰도 부저가 계속 울리지 않는다.
    CALIBRATING 상태는 보내지 않는다 (아두이노는 대기 상태가 됨).
    """
    global last_sent_state, last_sent_time
    if state not in STATE_CODES:
        return
    now_t = time.monotonic()
    if state == last_sent_state and now_t - last_sent_time < HEARTBEAT_INTERVAL:
        return
    last_sent_state = state
    last_sent_time = now_t
    if serial_conn is not None:
        try:
            serial_conn.write(STATE_CODES[state])
        except Exception as e:
            print(f"시리얼 전송 오류: {e}")



# BlazePose + Face Landmarker 설정
pose_options = vision.PoseLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=POSE_MODEL_PATH),
    running_mode=vision.RunningMode.VIDEO,
    num_poses=MAX_POSES,
)
pose_detector = vision.PoseLandmarker.create_from_options(pose_options)

# 눈 가림 판정에 사용 (블렌드셰이프 출력 필요)
face_options = vision.FaceLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=FACE_MODEL_PATH),
    running_mode=vision.RunningMode.VIDEO,
    num_faces=MAX_POSES,
    output_face_blendshapes=True,
    output_facial_transformation_matrixes=True,
)
face_detector = vision.FaceLandmarker.create_from_options(face_options)

cap = cv2.VideoCapture(CAMERA_INDEX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # 오래된 프레임이 쌓여 지연되는 것 방지 (지원 안 되는 카메라도 있음)

if not cap.isOpened():
    print("웹캠을 열 수 없습니다. 다른 카메라 앱이 실행 중인지 확인하세요.")
    pose_detector.close()
    face_detector.close()
    raise SystemExit

print("BlazePose 자세 감지 실행 성공!")
print("초기 5초 동안 모니터를 바라보며 편안한 기준 자세를 유지하세요. (눈이 카메라에 보여야 합니다)")
print("측정 정지 조건: 손이 얼굴 근처 / 기지개 / 여러 명 감지 / 눈이 가려질 만큼 고개 숙임")
print("R 키: 기준 자세 재측정 (의자/카메라 위치를 바꿨을 때) / V 키: 카메라 화면 켜기/끄기 / ESC 키: 종료")


# 상태 변수
start_time = time.monotonic()
last_timestamp_ms = -1
frame_count = 0
show_video = SHOW_VIDEO_AT_START
daily_log = DailyLog(LOG_PATH)
face_result = None            # FACE_EVERY_N 으로 건너뛴 프레임에서는 직전 결과 재사용
fps = 0.0
last_frame_time = None

state = "CALIBRATING"
calibration_start = None
calibration_samples = []
baseline = None

smoothed = None
reasons = []
reasons_eff = []
slouch_override = False
deltas = {"forward": 0.0, "drop": 0.0, "body_fwd": 0.0, "sh_drop": 0.0,
          "sh_tilt": 0.0, "head_tilt": 0.0}

eye_ema = None                # 부드럽게 만든 눈 가림 점수
face_found = False
pitch_ema = None

bad_start = None
good_start = None
look_down_start = None

hand_debounce = Debounce(HAND_DETECT_DURATION, 0.0)
multi_debounce = Debounce(MULTI_ON_DELAY, MULTI_OFF_DELAY)
stretch_debounce = Debounce(STRETCH_ON_DELAY, STRETCH_OFF_DELAY)
look_down_debounce = Debounce(LOOK_DOWN_ON_DELAY, LOOK_DOWN_OFF_DELAY)
ALL_DEBOUNCES = (hand_debounce, multi_debounce, stretch_debounce,
                 look_down_debounce)


def reset_calibration():
    global state, calibration_start, calibration_samples, baseline
    global smoothed, bad_start, good_start, look_down_start
    global reasons, reasons_eff, slouch_override, eye_ema, pitch_ema
    state = "CALIBRATING"
    calibration_start = None
    calibration_samples = []
    baseline = None
    smoothed = None
    bad_start = None
    good_start = None
    look_down_start = None
    reasons = []
    reasons_eff = []
    slouch_override = False
    eye_ema = None
    pitch_ema = None
    for d in ALL_DEBOUNCES:
        d.reset()


try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("영상 프레임을 읽을 수 없습니다.")
            break

        frame = cv2.flip(frame, 1)
        height, width = frame.shape[:2]

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        # 실제 경과 시간 기반 타임스탬프 (단조 증가 보장)
        now = time.monotonic() - start_time
        timestamp_ms = int(now * 1000)
        if timestamp_ms <= last_timestamp_ms:
            timestamp_ms = last_timestamp_ms + 1
        last_timestamp_ms = timestamp_ms

        if last_frame_time is not None and now > last_frame_time:
            inst_fps = 1.0 / (now - last_frame_time)
            fps = inst_fps if fps == 0.0 else 0.9 * fps + 0.1 * inst_fps
        last_frame_time = now

        pose_result = pose_detector.detect_for_video(mp_image, timestamp_ms)
        if face_result is None or frame_count % FACE_EVERY_N == 0:
            face_result = face_detector.detect_for_video(mp_image, timestamp_ms)
        frame_count += 1

        status_message = ""
        people_count = 0
        eye_threshold = EYE_HIDDEN_ABS

        if pose_result.pose_landmarks:
            poses = pose_result.pose_landmarks
            main_idx, other_idxs = find_main_person(poses)
            lm = poses[main_idx]
            people_count = 1 + len(other_idxs)

            shoulder_w = abs(lm[RIGHT_SHOULDER].x - lm[LEFT_SHOULDER].x)
            shoulder_ok = shoulder_w > 0.0001

            # 여러 명
            multi_flag = multi_debounce.update(len(other_idxs) > 0, now)

            # 손
            left_hand_d = right_hand_d = 999.0
            if shoulder_ok:
                left_hand_d = min_hand_distance(lm, LEFT_HAND_POINTS, shoulder_w)
                right_hand_d = min_hand_distance(lm, RIGHT_HAND_POINTS, shoulder_w)
            hand_candidate = (
                left_hand_d < HAND_FACE_THRESHOLD
                or right_hand_d < HAND_FACE_THRESHOLD
            )
            hand_flag = hand_debounce.update(hand_candidate, now)

            # 기지개
            stretch_candidate = shoulder_ok and is_stretching(lm, shoulder_w)
            stretch_flag = stretch_debounce.update(stretch_candidate, now)

            # 신뢰도
            vis_ok = (
                lm[LEFT_EAR].visibility >= VISIBILITY_THRESHOLD
                and lm[RIGHT_EAR].visibility >= VISIBILITY_THRESHOLD
                and lm[LEFT_SHOULDER].visibility >= VISIBILITY_THRESHOLD
                and lm[RIGHT_SHOULDER].visibility >= VISIBILITY_THRESHOLD
            )
            metrics = compute_metrics(lm) if vis_ok else None

            # 눈 가림(시선 아래) 판정
            face_idx = (
                pick_main_face(face_result, lm[NOSE], shoulder_w)
                if shoulder_ok else None
            )
            face_found = face_idx is not None

            if face_found:
                blend = (
                    face_result.face_blendshapes[face_idx]
                    if face_result.face_blendshapes else None
                )
                raw_eye = eye_hidden_score(blend)
                eye_ema = (
                    raw_eye if eye_ema is None
                    else EYE_EMA_ALPHA * raw_eye + (1 - EYE_EMA_ALPHA) * eye_ema
                )
                raw_pitch = head_pitch_deg(face_result, face_idx)
                if raw_pitch is not None:
                    pitch_ema = (
                        raw_pitch if pitch_ema is None
                        else PITCH_EMA_ALPHA * raw_pitch
                        + (1 - PITCH_EMA_ALPHA) * pitch_ema
                    )
            else:
                eye_ema = None
                pitch_ema = None

            if baseline is not None:
                eye_threshold = min(
                    baseline["eye_score"] + EYE_HIDDEN_DELTA,
                    EYE_SCORE_MAX_THRESHOLD,
                )
            else:
                eye_threshold = EYE_HIDDEN_ABS
            # 기준 자세 대비 머리 기울기 변화량 (각도 순환 처리, 절댓값)
            pitch_delta = None
            if (
                baseline is not None
                and pitch_ema is not None
                and "pitch" in baseline
            ):
                pitch_delta = abs(
                    ((pitch_ema - baseline["pitch"] + 180.0) % 360.0) - 180.0
                )
            pitch_threshold = PITCH_DELTA_DEG

            # 히스테리시스: 이미 시선 아래 상태면 해제 기준을 낮춰 깜빡임 방지
            if look_down_debounce.value:
                eye_threshold *= 0.8
                pitch_threshold *= 0.8

            # 손/기지개/여러 명 때문에 얼굴이 가려진 경우는 시선 아래로 세지 않음
            if not (hand_flag or stretch_flag or multi_flag):
                eyes_hidden = (
                    (not face_found)
                    or (USE_EYE_SCORE and eye_ema > eye_threshold)
                    or (
                        USE_HEAD_PITCH
                        and pitch_delta is not None
                        and pitch_delta > pitch_threshold
                    )
                )
                look_down_debounce.update(eyes_hidden, now)

            look_down_flag = look_down_debounce.value
            if look_down_flag:
                if look_down_start is None:
                    look_down_start = now
            else:
                look_down_start = None

            if metrics is not None:
                metrics["eye_score"] = eye_ema if eye_ema is not None else 0.0
                metrics["pitch"] = pitch_ema if pitch_ema is not None else 0.0

            usable = (
                metrics is not None
                and not multi_flag
                and not stretch_flag
                and not hand_flag
            )

            # 자세 평가
            if usable and baseline is not None:
                smoothed = smooth_metrics(smoothed, metrics, SMOOTHING_ALPHA)
                reasons, deltas = evaluate_posture(smoothed, baseline)

                if look_down_flag and SLOUCH_OVERRIDE_ENABLED:
                    # 눈이 가려진 동안은 머리 기반 지표가 오염되므로 상체 신호만 사용
                    reasons_eff = slouch_reasons_while_looking_down(reasons, deltas)
                    slouch_override = bool(reasons_eff)
                else:
                    reasons_eff = reasons
                    slouch_override = False

            # 정지 사유 (우선순위 순)
            if multi_flag:
                pause_reason = "MULTIPLE PEOPLE"
            elif stretch_flag:
                pause_reason = "STRETCHING"
            elif hand_flag:
                pause_reason = "HAND NEAR FACE"
            elif look_down_flag and not slouch_override:
                pause_reason = "LOOKING DOWN"
            elif metrics is None:
                pause_reason = "LOW VISIBILITY"
            else:
                pause_reason = ""

            # 상태 처리
            if state == "CALIBRATING":
                if pause_reason == "" and face_found:
                    if calibration_start is None:
                        calibration_start = now
                    calibration_samples.append(metrics)
                    elapsed = now - calibration_start
                    status_message = (
                        f"Calibrating {min(elapsed, CALIBRATION_DURATION):.1f}"
                        f" / {CALIBRATION_DURATION:.1f} sec - Keep looking at the monitor"
                    )

                    if (
                        elapsed >= CALIBRATION_DURATION
                        and len(calibration_samples) >= CALIBRATION_MIN_SAMPLES
                    ):
                        baseline = {
                            k: median(s[k] for s in calibration_samples)
                            for k in calibration_samples[0]
                        }
                        smoothed = dict(baseline)
                        state = "GOOD"
                        print("기준 자세 측정 완료!")
                        print(
                            "기준값: "
                            + ", ".join(f"{k}={v:.3f}" for k, v in baseline.items())
                        )
                else:
                    calibration_start = None
                    calibration_samples.clear()
                    if pause_reason:
                        status_message = (
                            f"Calibration reset - {PAUSE_MESSAGES[pause_reason].split(' - ')[0]}"
                        )
                    else:
                        status_message = "Calibration reset - Face not detected"

            else:
                if pause_reason:
                    bad_start = None
                    good_start = None

                    if (
                        pause_reason == "LOOKING DOWN"
                        and LOOK_DOWN_MAX_DURATION is not None
                        and look_down_start is not None
                        and now - look_down_start >= LOOK_DOWN_MAX_DURATION
                    ):
                        state = "BAD"
                        reasons_eff = ["LOOKING DOWN TOO LONG"]
                        status_message = "LOOKING DOWN TOO LONG"
                    else:
                        state = "PAUSED"
                        reasons_eff = []
                        status_message = PAUSE_MESSAGES[pause_reason]
                else:
                    if reasons_eff:
                        good_start = None
                        if bad_start is None:
                            bad_start = now
                        if now - bad_start >= BAD_DURATION:
                            state = "BAD"
                        elif state == "PAUSED":
                            state = "GOOD"
                    else:
                        bad_start = None
                        if state == "BAD":
                            if good_start is None:
                                good_start = now
                            if now - good_start >= GOOD_RECOVER_DURATION:
                                state = "GOOD"
                                good_start = None
                        else:
                            state = "GOOD"

                    if slouch_override:
                        status_message = "Eyes hidden + slouching"

            # 화면 표시
            draw_posture_guides(frame, lm, width, height, STATE_COLORS[state])
            for i in other_idxs:
                draw_other_person(frame, poses[i], width, height)

            put_text(frame, f"People: {people_count}",
                     (10, height - 115), (255, 255, 255), 0.5)
            put_text(frame, f"Left Hand-Face: {left_hand_d:.2f}",
                     (10, height - 90), (0, 255, 255), 0.5)
            put_text(frame, f"Right Hand-Face: {right_hand_d:.2f}",
                     (10, height - 65), (0, 255, 255), 0.5)
            put_text(
                frame,
                f"Hand: {hand_flag}  Stretch: {stretch_flag}  Multi: {multi_flag}",
                (10, height - 40), (0, 255, 255), 0.5,
            )
            put_text(
                frame,
                f"Vis L/R Ear: {lm[LEFT_EAR].visibility:.2f}/{lm[RIGHT_EAR].visibility:.2f}"
                f"  L/R Sh: {lm[LEFT_SHOULDER].visibility:.2f}/{lm[RIGHT_SHOULDER].visibility:.2f}",
                (10, height - 15), (255, 255, 255), 0.5,
            )

            # 눈 상태는 보정 중에도 표시 (임계값 튜닝용)
            eye_text = f"{eye_ema:.2f}" if eye_ema is not None else "--"
            pitch_text = f"{pitch_delta:.0f}" if pitch_delta is not None else "--"
            put_text(
                frame,
                f"Face: {'found' if face_found else 'LOST'}  "
                f"Eye: {eye_text}/{eye_threshold:.2f}  "
                f"Pitch: {pitch_text}/{pitch_threshold:.0f}deg",
                (10, 100), (255, 255, 0), 0.5,
            )

            if baseline is not None and smoothed is not None:
                rows = [
                    f"Forward : {deltas['forward']:+.3f} (th {FORWARD_THRESHOLD})",
                    f"NeckDrop: {deltas['drop']:+.3f} (th {DROP_THRESHOLD})",
                    f"BodyFwd : {deltas['body_fwd']:+.3f} (th {BODY_FORWARD_THRESHOLD})",
                    f"ShDrop  : {deltas['sh_drop']:+.3f} (th {SHOULDER_DROP_THRESHOLD})",
                    f"ShTilt  : {deltas['sh_tilt']:.3f} (th {SHOULDER_TILT_THRESHOLD})",
                    f"HeadTilt: {deltas['head_tilt']:.3f} (th {HEAD_TILT_THRESHOLD})",
                ]
                for i, row in enumerate(rows):
                    put_text(frame, row, (10, 125 + 25 * i),
                             (255, 255, 0), 0.5)

                if reasons_eff:
                    put_text(frame, "Cause: " + ", ".join(reasons_eff),
                             (10, 125 + 25 * len(rows) + 10),
                             (0, 0, 255), 0.55)

        else:
            # 포즈 미검출
            for d in ALL_DEBOUNCES:
                d.reset()
            look_down_start = None
            slouch_override = False
            eye_ema = None
            pitch_ema = None

            if state == "CALIBRATING":
                calibration_start = None
                calibration_samples.clear()
                status_message = "No pose detected - Calibration reset"
            else:
                state = "PAUSED"
                bad_start = None
                good_start = None
                reasons_eff = []
                status_message = "No pose detected - Measurement Paused"

        # 하루 기록 갱신
        daily_log.update(state, now)
        today_text = daily_log.summary_text()

        # 상태 헤더
        put_text(frame, f"STATE: {state}", (10, 35),
                 STATE_COLORS[state], 0.9, 2)
        if status_message:
            put_text(frame, status_message, (10, 70),
                     STATE_COLORS[state], 0.55)

        put_text(frame, f"FPS: {fps:.1f}", (width - 120, 50),
                 (255, 255, 255), 0.5)

        put_text(frame, today_text, (10, height - 140), (255, 255, 0), 0.5)

        # 시리얼 연결 상태 표시 (우측 상단)
        if serial_conn is not None:
            put_text(frame, f"Arduino: {SERIAL_PORT}  sent: {last_sent_state}",
                     (width - 330, 25), (0, 255, 0), 0.5)
        else:
            put_text(frame, "Arduino: OFF (PC only)",
                     (width - 250, 25), (150, 150, 150), 0.5)

        if state == "BAD":
            cv2.rectangle(frame, (0, 0), (width - 1, height - 1),
                          (0, 0, 255), 6)

        send_state(state)

        if show_video:
            cv2.imshow(WINDOW_MAIN, frame)
        else:
            # 카메라 화면을 끄면 영상 출력 부하가 줄어든다.
            # 키 입력을 받으려면 창이 하나는 있어야 해서 작은 상태 패널을 띄운다.
            panel = np.zeros((165, 520, 3), dtype=np.uint8)
            put_text(panel, f"STATE: {state}", (10, 30),
                     STATE_COLORS[state], 0.8, 2)
            put_text(panel, f"FPS: {fps:.1f}", (10, 55), (255, 255, 255), 0.5)
            if serial_conn is not None:
                put_text(panel, f"Arduino: {SERIAL_PORT}  sent: {last_sent_state}",
                         (10, 77), (0, 255, 0), 0.5)
            else:
                put_text(panel, "Arduino: OFF (PC only)",
                         (10, 77), (150, 150, 150), 0.5)
            if status_message:
                put_text(panel, status_message, (10, 99),
                         STATE_COLORS[state], 0.45)
            put_text(panel, today_text, (10, 121), (255, 255, 0), 0.5)
            put_text(panel, "V: show camera   R: recalibrate   ESC: quit",
                     (10, 150), (150, 150, 150), 0.45)
            cv2.imshow(WINDOW_PANEL, panel)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            break
        if key in (ord("v"), ord("V")):
            show_video = not show_video
            try:
                cv2.destroyWindow(WINDOW_PANEL if show_video else WINDOW_MAIN)
            except cv2.error:
                pass
        if key in (ord("r"), ord("R")):
            reset_calibration()
            print("기준 자세를 다시 측정합니다.")

finally:
    daily_log.save()
    r = daily_log.row
    print(
        f"오늘 기록: 정상 {fmt_duration(r['good_sec'])}, "
        f"불량 {fmt_duration(r['bad_sec'])} ({r['bad_events']}회), "
        f"일시정지 {fmt_duration(r['paused_sec'])}"
    )
    print(f"기록 파일: {LOG_PATH}")
    
    # ── 이 아래에 그래프 코드를 넣으면 종료될 때 그래프가 뜸 ──
    import pandas as pd
    import matplotlib.pyplot as plt
    
    df = pd.read_csv(LOG_PATH)
    if not df.empty:
        plt.figure(figsize=(10, 5))
        plt.plot(df["date"], df["good_sec"] / 60, marker="o", label="Good (min)", color="green")
        plt.plot(df["date"], df["bad_sec"] / 60, marker="o", label="Bad (min)", color="red")
        plt.xlabel("Date")
        plt.ylabel("Time (Minutes)")
        plt.title("Daily Posture Log")
        plt.legend()
        plt.grid(True)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()
    cap.release()
    pose_detector.close()
    face_detector.close()
    if serial_conn is not None:
        try:
            serial_conn.write(STATE_CODES["PAUSED"])  # 종료 시 경고음 끄기
        except Exception:
            pass
        serial_conn.close()
    cv2.destroyAllWindows()
    print("프로그램 종료")