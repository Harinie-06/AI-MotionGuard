from flask import Flask, render_template, Response, jsonify
import cv2
import mediapipe as mp
import math
import os
import time
import threading
from collections import deque
from datetime import datetime


# =========================================================
# FLASK
# =========================================================

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "pose_landmarker_full.task"
)

RECORDING_DIR = os.path.join(
    BASE_DIR,
    "recordings"
)

os.makedirs(RECORDING_DIR, exist_ok=True)


if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "\npose_landmarker_full.task not found.\n"
        "Put it here:\n" + MODEL_PATH
    )


# =========================================================
# MEDIAPIPE
# =========================================================

BaseOptions = mp.tasks.BaseOptions
RunningMode = mp.tasks.vision.RunningMode
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions


options = PoseLandmarkerOptions(

    base_options=BaseOptions(
        model_asset_path=MODEL_PATH
    ),

    running_mode=RunningMode.IMAGE,

    num_poses=10,

    min_pose_detection_confidence=0.45,

    min_pose_presence_confidence=0.45,

    min_tracking_confidence=0.45
)


landmarker = PoseLandmarker.create_from_options(
    options
)


# =========================================================
# CAMERA
# =========================================================

camera = None

camera_running = False

camera_lock = threading.Lock()

CAMERA_INDEX = 0


# =========================================================
# RECORDING
# =========================================================

recording = False

video_writer = None

record_start_time = 0

recording_file = ""

RECORD_SECONDS = 10


# =========================================================
# PLAYER MEMORY
# =========================================================

previous_player = {}

previous_speed = {}

high_streak = {}

medium_streak = {}


# =========================================================
# EVENT HISTORY
# =========================================================

event_history = deque(maxlen=20)

last_event_time = {}


# =========================================================
# LATEST DATA
# =========================================================

latest_data = {

    "camera": False,

    "overall_risk": "NORMAL",

    "players": 0,

    "score": 0,

    "possibility": 0,

    "recording": False,

    "recording_file": "",

    "player_data": {},

    "events": []
}


# =========================================================
# START CAMERA
# =========================================================

def start_camera():

    global camera
    global camera_running

    with camera_lock:

        if camera_running:
            return True

        camera = cv2.VideoCapture(
            CAMERA_INDEX,
            cv2.CAP_DSHOW
        )

        if not camera.isOpened():

            camera.release()

            camera = cv2.VideoCapture(
                CAMERA_INDEX
            )

        if not camera.isOpened():

            camera = None

            camera_running = False

            return False

        camera.set(
            cv2.CAP_PROP_FRAME_WIDTH,
            1280
        )

        camera.set(
            cv2.CAP_PROP_FRAME_HEIGHT,
            720
        )

        camera.set(
            cv2.CAP_PROP_FPS,
            30
        )

        camera_running = True

        latest_data["camera"] = True

        return True


# =========================================================
# STOP CAMERA
# =========================================================

def stop_camera():

    global camera
    global camera_running
    global recording
    global video_writer

    with camera_lock:

        camera_running = False

        if camera is not None:

            camera.release()

            camera = None

        if video_writer is not None:

            video_writer.release()

            video_writer = None

        recording = False

        latest_data["camera"] = False

        latest_data["recording"] = False

        latest_data["recording_file"] = ""

        latest_data["overall_risk"] = "NORMAL"

        latest_data["players"] = 0

        latest_data["score"] = 0

        latest_data["possibility"] = 0

        latest_data["player_data"] = {}

        latest_data["events"] = []

    return True


# =========================================================
# ANGLE
# =========================================================

def angle_between(a, b, c):

    try:

        ba_x = a.x - b.x
        ba_y = a.y - b.y

        bc_x = c.x - b.x
        bc_y = c.y - b.y

        dot = (
            ba_x * bc_x +
            ba_y * bc_y
        )

        mag1 = math.sqrt(
            ba_x ** 2 +
            ba_y ** 2
        )

        mag2 = math.sqrt(
            bc_x ** 2 +
            bc_y ** 2
        )

        if mag1 < 0.0001 or mag2 < 0.0001:
            return 0.0

        cos_value = dot / (mag1 * mag2)

        cos_value = max(
            -1.0,
            min(1.0, cos_value)
        )

        return math.degrees(
            math.acos(cos_value)
        )

    except:

        return 0.0


# =========================================================
# FLEXION
# =========================================================

def flexion_angle(raw_angle):

    value = 180.0 - raw_angle

    return max(
        0.0,
        min(180.0, value)
    )


# =========================================================
# VERTICAL ANGLE
# =========================================================

def angle_from_vertical(a, b):

    dx = b.x - a.x

    dy = b.y - a.y

    length = math.sqrt(
        dx ** 2 +
        dy ** 2
    )

    if length < 0.0001:
        return 0.0

    cos_value = dy / length

    cos_value = max(
        -1.0,
        min(1.0, cos_value)
    )

    return math.degrees(
        math.acos(cos_value)
    )


# =========================================================
# DISTANCE
# =========================================================

def distance(a, b):

    return math.sqrt(
        (a.x - b.x) ** 2 +
        (a.y - b.y) ** 2
    )


# =========================================================
# MIDPOINT
# =========================================================

def midpoint(a, b):

    class Point:
        pass

    p = Point()

    p.x = (a.x + b.x) / 2.0
    p.y = (a.y + b.y) / 2.0

    return p


# =========================================================
# CLASSIFY
# =========================================================

def classify_angle(
    value,
    low_max,
    medium_max
):

    if value <= low_max:

        return "LOW"

    elif value <= medium_max:

        return "MEDIUM"

    return "HIGH"


# =========================================================
# SPORTS PARAMETERS
# =========================================================

def classify_parameters(
    shoulder,
    elbow,
    wrist,
    hip,
    knee,
    ankle,
    trunk,
    speed,
    acceleration,
    symmetry
):

    return {

        # Sports shoulder range
        "shoulder":
            classify_angle(
                shoulder,
                90,
                135
            ),

        # Sports elbow range
        "elbow":
            classify_angle(
                elbow,
                130,
                155
            ),

        # Sports wrist range
        "wrist":
            classify_angle(
                wrist,
                130,
                155
            ),

        # Sports hip range
        "hip":
            classify_angle(
                hip,
                110,
                145
            ),

        # Sports knee range
        "knee":
            classify_angle(
                knee,
                120,
                155
            ),

        # Sports ankle range
        "ankle":
            classify_angle(
                ankle,
                45,
                70
            ),

        # Trunk
        "trunk":
            classify_angle(
                trunk,
                25,
                40
            ),

        # Speed
        "speed":
            classify_angle(
                speed,
                1.5,
                3.5
            ),

        # Acceleration
        "acceleration":
            classify_angle(
                acceleration,
                1.5,
                3.5
            ),

        # Symmetry
        "symmetry":
            classify_angle(
                symmetry,
                12,
                25
            )
    }


# =========================================================
# RISK CALCULATION
# =========================================================

def calculate_risk(statuses):

    high = 0
    medium = 0

    for value in statuses.values():

        if value == "HIGH":
            high += 1

        elif value == "MEDIUM":
            medium += 1

    # Strong sports-risk logic

    if high >= 2:

        risk = "HIGH"

    elif high == 1 and medium >= 2:

        risk = "HIGH"

    elif medium >= 4:

        risk = "MEDIUM"

    elif high == 1:

        risk = "MEDIUM"

    elif medium >= 2:

        risk = "MEDIUM"

    else:

        risk = "LOW"

    score = (
        high * 2 +
        medium
    )

    possibility = min(
        99,
        score * 7
    )

    return (
        risk,
        score,
        possibility
    )


# =========================================================
# MOVEMENT
# =========================================================

def classify_movement(
    speed,
    acceleration,
    knee,
    hip,
    ankle
):

    if (
        speed >= 3.0 and
        acceleration >= 2.0
    ):

        return "Sprinting"

    if speed >= 1.5:

        return "Running"

    if (
        knee >= 100 and
        ankle >= 35
    ):

        return "Dynamic Movement"

    if speed >= 0.5:

        return "Walking"

    return "Standing / Normal"


# =========================================================
# POSSIBLE INJURY
# =========================================================

def determine_possible_injury(
    statuses,
    risk
):

    # Normal
    if risk == "LOW":

        return (
            "No Significant Injury Risk"
        )


    # Highest priority
    if statuses.get("knee") == "HIGH":

        return (
            "Possible Knee Injury Risk"
        )


    if statuses.get("ankle") == "HIGH":

        return (
            "Possible Ankle Injury Risk"
        )


    if statuses.get("hip") == "HIGH":

        return (
            "Possible Hip Strain Risk"
        )


    if statuses.get("shoulder") == "HIGH":

        return (
            "Possible Shoulder Injury Risk"
        )


    if statuses.get("elbow") == "HIGH":

        return (
            "Possible Elbow Injury Risk"
        )


    if statuses.get("wrist") == "HIGH":

        return (
            "Possible Wrist Injury Risk"
        )


    if statuses.get("trunk") == "HIGH":

        return (
            "Possible Lower Back Strain Risk"
        )


    # Multiple lower body
    lower_body = 0

    if statuses.get("knee") in [
        "MEDIUM",
        "HIGH"
    ]:

        lower_body += 1

    if statuses.get("ankle") in [
        "MEDIUM",
        "HIGH"
    ]:

        lower_body += 1

    if statuses.get("hip") in [
        "MEDIUM",
        "HIGH"
    ]:

        lower_body += 1

    if lower_body >= 2:

        return (
            "Possible Lower Limb Injury Risk"
        )


    if risk == "MEDIUM":

        return (
            "Possible Movement-Related Injury Risk"
        )


    return (
        "No Significant Injury Risk"
    )


# =========================================================
# AFFECTED AREA
# =========================================================

def determine_area(statuses):

    priority = [

        (
            "knee",
            "Knee"
        ),

        (
            "ankle",
            "Ankle"
        ),

        (
            "hip",
            "Hip"
        ),

        (
            "shoulder",
            "Shoulder"
        ),

        (
            "elbow",
            "Elbow"
        ),

        (
            "wrist",
            "Wrist"
        ),

        (
            "trunk",
            "Trunk"
        )
    ]

    for key, area in priority:

        if statuses.get(key) == "HIGH":

            return area

    return "-"


# =========================================================
# ANALYZE PLAYER
# =========================================================

def analyze_player(
    landmarks,
    player_id
):

    # -----------------------------------------------------
    # LANDMARKS
    # -----------------------------------------------------

    LS = landmarks[11]
    RS = landmarks[12]

    LE = landmarks[13]
    RE = landmarks[14]

    LW = landmarks[15]
    RW = landmarks[16]

    LH = landmarks[23]
    RH = landmarks[24]

    LK = landmarks[25]
    RK = landmarks[26]

    LA = landmarks[27]
    RA = landmarks[28]

    LF = landmarks[31]
    RF = landmarks[32]

    LI = landmarks[19]
    RI = landmarks[20]


    # -----------------------------------------------------
    # SHOULDER
    # -----------------------------------------------------

    left_shoulder = angle_from_vertical(
        LS,
        LE
    )

    right_shoulder = angle_from_vertical(
        RS,
        RE
    )

    shoulder = (
        left_shoulder +
        right_shoulder
    ) / 2.0


    # -----------------------------------------------------
    # ELBOW
    # -----------------------------------------------------

    left_elbow = flexion_angle(
        angle_between(
            LS,
            LE,
            LW
        )
    )

    right_elbow = flexion_angle(
        angle_between(
            RS,
            RE,
            RW
        )
    )

    elbow = (
        left_elbow +
        right_elbow
    ) / 2.0


    # -----------------------------------------------------
    # WRIST
    # -----------------------------------------------------

    left_wrist = flexion_angle(
        angle_between(
            LE,
            LW,
            LI
        )
    )

    right_wrist = flexion_angle(
        angle_between(
            RE,
            RW,
            RI
        )
    )

    wrist = (
        left_wrist +
        right_wrist
    ) / 2.0


    # -----------------------------------------------------
    # HIP
    # -----------------------------------------------------

    left_hip = flexion_angle(
        angle_between(
            LS,
            LH,
            LK
        )
    )

    right_hip = flexion_angle(
        angle_between(
            RS,
            RH,
            RK
        )
    )

    hip = (
        left_hip +
        right_hip
    ) / 2.0


    # -----------------------------------------------------
    # KNEE
    # -----------------------------------------------------

    left_knee = flexion_angle(
        angle_between(
            LH,
            LK,
            LA
        )
    )

    right_knee = flexion_angle(
        angle_between(
            RH,
            RK,
            RA
        )
    )

    knee = (
        left_knee +
        right_knee
    ) / 2.0


    # -----------------------------------------------------
    # ANKLE
    # -----------------------------------------------------

    left_ankle = flexion_angle(
        angle_between(
            LK,
            LA,
            LF
        )
    )

    right_ankle = flexion_angle(
        angle_between(
            RK,
            RA,
            RF
        )
    )

    ankle = (
        left_ankle +
        right_ankle
    ) / 2.0


    # -----------------------------------------------------
    # TRUNK
    # -----------------------------------------------------

    shoulder_mid = midpoint(
        LS,
        RS
    )

    hip_mid = midpoint(
        LH,
        RH
    )

    dx = (
        shoulder_mid.x -
        hip_mid.x
    )

    dy = (
        shoulder_mid.y -
        hip_mid.y
    )

    length = math.sqrt(
        dx ** 2 +
        dy ** 2
    )

    if length > 0:

        cos_value = -dy / length

        cos_value = max(
            -1,
            min(1, cos_value)
        )

        trunk = math.degrees(
            math.acos(cos_value)
        )

    else:

        trunk = 0.0


    # -----------------------------------------------------
    # POSITION
    # -----------------------------------------------------

    current_position = (

        shoulder_mid.x,

        shoulder_mid.y,

        hip_mid.x,

        hip_mid.y
    )

    body_scale = max(
        distance(
            shoulder_mid,
            hip_mid
        ),
        0.15
    )


    # -----------------------------------------------------
    # SPEED
    # -----------------------------------------------------

    raw_speed = 0.0

    if player_id in previous_player:

        old = previous_player[
            player_id
        ]

        dx = (
            current_position[0] -
            old[0]
        )

        dy = (
            current_position[1] -
            old[1]
        )

        movement = math.sqrt(
            dx ** 2 +
            dy ** 2
        )

        raw_speed = (
            movement /
            body_scale
        )

    previous_player[
        player_id
    ] = current_position

    old_speed = previous_speed.get(
        player_id,
        0.0
    )

    speed = (
        old_speed * 0.94 +
        raw_speed * 0.06
    )

    speed = min(
        5.0,
        speed
    )


    # -----------------------------------------------------
    # ACCELERATION
    # -----------------------------------------------------

    acceleration = abs(
        speed -
        old_speed
    )

    acceleration = min(
        5.0,
        acceleration
    )

    previous_speed[
        player_id
    ] = speed


    # -----------------------------------------------------
    # SYMMETRY
    # -----------------------------------------------------

    knee_difference = abs(
        left_knee -
        right_knee
    )

    hip_difference = abs(
        left_hip -
        right_hip
    )

    shoulder_difference = abs(
        left_shoulder -
        right_shoulder
    )

    symmetry = (
        knee_difference +
        hip_difference +
        shoulder_difference
    ) / 3.0

    symmetry = min(
        45.0,
        symmetry
    )


    # -----------------------------------------------------
    # STATUS
    # -----------------------------------------------------

    statuses = classify_parameters(

        shoulder,
        elbow,
        wrist,
        hip,
        knee,
        ankle,
        trunk,
        speed,
        acceleration,
        symmetry
    )


    # -----------------------------------------------------
    # RAW RISK
    # -----------------------------------------------------

    raw_risk, score, possibility = (
        calculate_risk(
            statuses
        )
    )


    # -----------------------------------------------------
    # TEMPORAL FILTER
    # -----------------------------------------------------

    if raw_risk == "HIGH":

        high_streak[player_id] = (
            high_streak.get(
                player_id,
                0
            ) + 1
        )

    else:

        high_streak[player_id] = 0


    if raw_risk == "MEDIUM":

        medium_streak[player_id] = (
            medium_streak.get(
                player_id,
                0
            ) + 1
        )

    else:

        medium_streak[player_id] = 0


    # Sustained abnormal movement
    if high_streak.get(
        player_id,
        0
    ) >= 15:

        risk = "HIGH"

    elif medium_streak.get(
        player_id,
        0
    ) >= 10:

        risk = "MEDIUM"

    else:

        risk = "LOW"


    # -----------------------------------------------------
    # MOVEMENT
    # -----------------------------------------------------

    movement = classify_movement(
        speed,
        acceleration,
        knee,
        hip,
        ankle
    )


    # -----------------------------------------------------
    # AFFECTED AREA
    # -----------------------------------------------------

    affected_area = determine_area(
        statuses
    )


    # -----------------------------------------------------
    # POSSIBLE INJURY
    # -----------------------------------------------------

    possible_injury = (
        determine_possible_injury(
            statuses,
            risk
        )
    )


    # -----------------------------------------------------
    # REASON
    # -----------------------------------------------------

    high_parameters = [

        key

        for key, value
        in statuses.items()

        if value == "HIGH"
    ]


    if risk == "HIGH":

        if high_parameters:

            reason = ", ".join(

                name.capitalize() +
                " movement high"

                for name
                in high_parameters
            )

        else:

            reason = (
                "Sustained abnormal "
                "sports movement"
            )


    elif risk == "MEDIUM":

        reason = (
            "Moderate movement "
            "deviation detected"
        )


    else:

        reason = (
            "Movement within "
            "sports range"
        )


    # -----------------------------------------------------
    # PARAMETERS
    # -----------------------------------------------------

    parameters = {

        "shoulder": {
            "value": round(
                shoulder,
                1
            ),
            "status":
                statuses["shoulder"]
        },

        "elbow": {
            "value": round(
                elbow,
                1
            ),
            "status":
                statuses["elbow"]
        },

        "wrist": {
            "value": round(
                wrist,
                1
            ),
            "status":
                statuses["wrist"]
        },

        "hip": {
            "value": round(
                hip,
                1
            ),
            "status":
                statuses["hip"]
        },

        "knee": {
            "value": round(
                knee,
                1
            ),
            "status":
                statuses["knee"]
        },

        "ankle": {
            "value": round(
                ankle,
                1
            ),
            "status":
                statuses["ankle"]
        },

        "trunk": {
            "value": round(
                trunk,
                1
            ),
            "status":
                statuses["trunk"]
        },

        "speed": {
            "value": round(
                speed,
                2
            ),
            "status":
                statuses["speed"]
        },

        "acceleration": {
            "value": round(
                acceleration,
                2
            ),
            "status":
                statuses["acceleration"]
        },

        "symmetry": {
            "value": round(
                symmetry,
                1
            ),
            "status":
                statuses["symmetry"]
        }
    }


    # -----------------------------------------------------
    # SIDE VALUES
    # -----------------------------------------------------

    sides = {

        "left_shoulder":
            round(
                left_shoulder,
                1
            ),

        "right_shoulder":
            round(
                right_shoulder,
                1
            ),

        "left_elbow":
            round(
                left_elbow,
                1
            ),

        "right_elbow":
            round(
                right_elbow,
                1
            ),

        "left_knee":
            round(
                left_knee,
                1
            ),

        "right_knee":
            round(
                right_knee,
                1
            )
    }


    return {

        "player":
            player_id,

        "risk":
            risk,

        "score":
            score,

        "possibility":
            possibility,

        "movement":
            movement,

        "affected_area":
            affected_area,

        "reason":
            reason,

        "possible_injury":
            possible_injury,

        "parameters":
            parameters,

        "sides":
            sides
    }


# =========================================================
# SKELETON
# =========================================================

CONNECTIONS = [

    (11, 12),

    (11, 13),
    (13, 15),

    (12, 14),
    (14, 16),

    (11, 23),
    (12, 24),

    (23, 24),

    (23, 25),
    (25, 27),

    (24, 26),
    (26, 28),

    (27, 29),
    (29, 31),

    (28, 30),
    (30, 32)
]


# =========================================================
# DRAW PLAYER
# =========================================================

def draw_player(
    frame,
    landmarks,
    player
):

    h, w = frame.shape[:2]

    risk = player["risk"]


    # -----------------------------------------------------
    # BOX
    # -----------------------------------------------------

    xs = [
        int(p.x * w)
        for p in landmarks
        if p.visibility > 0.3
    ]

    ys = [
        int(p.y * h)
        for p in landmarks
        if p.visibility > 0.3
    ]


    if xs and ys:

        x1 = max(
            0,
            min(xs) - 20
        )

        y1 = max(
            0,
            min(ys) - 20
        )

        x2 = min(
            w - 1,
            max(xs) + 20
        )

        y2 = min(
            h - 1,
            max(ys) + 20
        )


        if risk == "HIGH":

            box_color = (
                0,
                0,
                255
            )

        elif risk == "MEDIUM":

            box_color = (
                0,
                200,
                255
            )

        else:

            box_color = (
                0,
                220,
                80
            )


        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            box_color,
            2
        )


        cv2.putText(
            frame,
            player["player"],
            (
                x1,
                max(
                    25,
                    y1 - 8
                )
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            box_color,
            2
        )


    # -----------------------------------------------------
    # SKELETON
    # -----------------------------------------------------

    skeleton_color = (
        0,
        220,
        80
    )


    for a, b in CONNECTIONS:

        if a >= len(landmarks):
            continue

        if b >= len(landmarks):
            continue

        pa = landmarks[a]

        pb = landmarks[b]


        if (
            pa.visibility < 0.3 or
            pb.visibility < 0.3
        ):

            continue


        x1 = int(
            pa.x * w
        )

        y1 = int(
            pa.y * h
        )

        x2 = int(
            pb.x * w
        )

        y2 = int(
            pb.y * h
        )


        cv2.line(
            frame,
            (x1, y1),
            (x2, y2),
            skeleton_color,
            3
        )


    # -----------------------------------------------------
    # DOTS
    # -----------------------------------------------------

    for p in landmarks:

        if p.visibility < 0.3:
            continue

        x = int(
            p.x * w
        )

        y = int(
            p.y * h
        )

        cv2.circle(
            frame,
            (x, y),
            4,
            (0, 255, 100),
            -1
        )


# =========================================================
# EVENT
# =========================================================

def register_event(player):

    player_id = player["player"]

    risk = player["risk"]


    if risk == "LOW":
        return


    now = time.time()

    old_time = last_event_time.get(
        player_id,
        0
    )


    if now - old_time < 2.0:
        return


    last_event_time[
        player_id
    ] = now


    event = {

        "time":
            datetime.now().strftime(
                "%H:%M:%S"
            ),

        "player":
            player_id,

        "risk":
            risk,

        "area":
            player["affected_area"],

        "reason":
            player["possible_injury"]
    }


    event_history.appendleft(
        event
    )


# =========================================================
# PROCESS FRAME
# =========================================================

def process_frame(frame):

    global latest_data


    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )


    mp_image = mp.Image(
        image_format=
        mp.ImageFormat.SRGB,
        data=rgb
    )


    result = landmarker.detect(
        mp_image
    )


    players = {}


    if result.pose_landmarks:

        for index, landmarks in enumerate(
            result.pose_landmarks[:10]
        ):

            player_id = (
                f"P{index + 1:02d}"
            )


            player = analyze_player(
                landmarks,
                player_id
            )


            players[player_id] = player


            draw_player(
                frame,
                landmarks,
                player
            )


            register_event(
                player
            )


    # -----------------------------------------------------
    # NO PLAYERS
    # -----------------------------------------------------

    if not players:

        latest_data = {

            "camera": True,

            "overall_risk": "NORMAL",

            "players": 0,

            "score": 0,

            "possibility": 0,

            "recording":
                recording,

            "recording_file":
                recording_file,

            "player_data": {},

            "events":
                list(event_history)
        }


        return frame


    # -----------------------------------------------------
    # OVERALL RISK
    # -----------------------------------------------------

    risk_values = [

        p["risk"]

        for p in players.values()
    ]


    if "HIGH" in risk_values:

        overall_risk = "HIGH"

    elif "MEDIUM" in risk_values:

        overall_risk = "MEDIUM"

    else:

        overall_risk = "NORMAL"


    score = max(
        p["score"]
        for p in players.values()
    )


    possibility = max(
        p["possibility"]
        for p in players.values()
    )


    latest_data = {

        "camera": True,

        "overall_risk":
            overall_risk,

        "players":
            len(players),

        "score":
            score,

        "possibility":
            possibility,

        "recording":
            recording,

        "recording_file":
            recording_file,

        "player_data":
            players,

        "events":
            list(event_history)
    }


    return frame


# =========================================================
# RESET MEMORY
# =========================================================

def reset_player_memory():

    previous_player.clear()

    previous_speed.clear()

    high_streak.clear()

    medium_streak.clear()


# =========================================================
# VIDEO
# =========================================================

def generate_frames():

    global recording
    global video_writer
    global record_start_time
    global recording_file


    while True:

        if not camera_running:

            time.sleep(0.1)

            continue


        with camera_lock:

            if camera is None:
                continue

            success, frame = camera.read()


        if not success:

            time.sleep(0.05)

            continue


        # Mirror
        frame = cv2.flip(
            frame,
            1
        )


        # AI analysis
        frame = process_frame(
            frame
        )


        # -------------------------------------------------
        # START 10 SECOND RECORDING
        # -------------------------------------------------

        if (
            latest_data["overall_risk"]
            == "HIGH"
            and
            not recording
        ):

            height, width = (
                frame.shape[:2]
            )


            timestamp = (
                datetime.now()
                .strftime(
                    "%Y%m%d_%H%M%S"
                )
            )


            recording_file = (
                f"risk_{timestamp}.mp4"
            )


            full_path = os.path.join(
                RECORDING_DIR,
                recording_file
            )


            fourcc = (
                cv2.VideoWriter_fourcc(
                    *"mp4v"
                )
            )


            video_writer = cv2.VideoWriter(

                full_path,

                fourcc,

                20.0,

                (width, height)
            )


            if video_writer.isOpened():

                recording = True

                record_start_time = (
                    time.time()
                )

            else:

                video_writer = None

                recording = False


        # -------------------------------------------------
        # RECORD
        # -------------------------------------------------

        if recording:

            if video_writer is not None:

                video_writer.write(
                    frame
                )


            if (
                time.time()
                -
                record_start_time
                >= RECORD_SECONDS
            ):

                if video_writer is not None:

                    video_writer.release()


                video_writer = None

                recording = False


                latest_data[
                    "recording"
                ] = False


        latest_data[
            "recording"
        ] = recording


        # -------------------------------------------------
        # JPEG
        # -------------------------------------------------

        ok, buffer = cv2.imencode(
            ".jpg",
            frame
        )


        if not ok:
            continue


        yield (

            b"--frame\r\n"

            b"Content-Type: image/jpeg\r\n\r\n"

            +
            buffer.tobytes()

            +
            b"\r\n"
        )


# =========================================================
# ROUTES
# =========================================================

@app.route("/")
def index():

    return render_template(
        "index.html"
    )


@app.route("/video_feed")
def video_feed():

    return Response(

        generate_frames(),

        mimetype=
        "multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/api/start")
def api_start():

    success = start_camera()


    if success:

        return jsonify({
            "success": True
        })


    return jsonify({

        "success": False,

        "error":
            "Camera could not be opened"
    })


@app.route("/api/stop")
def api_stop():

    stop_camera()

    reset_player_memory()

    return jsonify({
        "success": True
    })


@app.route("/api/risk")
def api_risk():

    if not camera_running:

        return jsonify({

            "camera": False,

            "overall_risk":
                "NORMAL",

            "players": 0,

            "score": 0,

            "possibility": 0,

            "recording": False,

            "recording_file": "",

            "player_data": {},

            "events": []
        })


    return jsonify(
        latest_data
    )


@app.route("/api/health")
def api_health():

    return jsonify({

        "camera":
            camera_running,

        "recording":
            recording,

        "model":
            os.path.exists(
                MODEL_PATH
            )
    })


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    app.run(

        host="127.0.0.1",

        port=5000,

        debug=False,

        threaded=True
    )