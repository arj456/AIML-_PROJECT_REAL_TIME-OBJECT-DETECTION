import cv2
from ultralytics import YOLO

# =========================================================
# 1. LOAD YOLO MODEL
# =========================================================
model = YOLO("yolov8s.pt")
# Faster version:
# model = YOLO("yolov8n.pt")


# =========================================================
# 2. VIDEO PATH
# =========================================================

VIDEO_PATH = "CCTV FOOTAGE  HIGHWAY 1.mp4"

# =========================================================
# 3. VIDEO INFORMATION
# =========================================================

cap = cv2.VideoCapture(VIDEO_PATH)
frame_counter = 0

if not cap.isOpened():
    print("Error: Cannot open video")
    exit()

FPS = cap.get(cv2.CAP_PROP_FPS)

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
duration = total_frames / FPS

print("FPS:", FPS)
print("Total Frames:", total_frames)
print("Video Duration:", duration, "seconds")

H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

print("Width :", W)
print("Height:", H)
print("FPS   :", FPS)


# =========================================================
# 4. COUNTING LINE
# =========================================================

LINE_Y = H // 2


# =========================================================
# 5. VARIABLES
# =========================================================

previous_positions = {}

# Stores crossing information for every tracked object
object_events = {}

# Total IN/OUT counts for each object type
counts_in = {
    "person": 0,
    "bicycle": 0,
    "motorcycle": 0,
    "car": 0,
    "bus": 0,
    "truck": 0
}

counts_out = {
    "person": 0,
    "bicycle": 0,
    "motorcycle": 0,
    "car": 0,
    "bus": 0,
    "truck": 0
}


# =========================================================
# 6. TIME FUNCTION
# =========================================================

def format_time(seconds):

    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds = int(seconds % 60)

    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


# =========================================================
# 7. TRACKING
# =========================================================

for result in model.track(
        source=VIDEO_PATH,
        stream=True,
        classes=[0, 1, 2, 3, 5, 7],   #0 = Person,1 = Bicycle,2 = Car,3 = Motorcycle,5= bus,7 = Truck
        imgsz=640,
        persist=True,
        tracker="bytetrack.yaml"
    ):

    frame = result.orig_img

    # Current frame number
    frame_number = int(
        result.speed.get("preprocess", 0)
    )

    # Get video frame position
    current_frame = int(
        result.boxes.id.shape[0]
    ) if result.boxes.id is not None else 0


    # =====================================================
    # CURRENT VIDEO TIME
    # =====================================================

    video_position = result.boxes

    # Use OpenCV-style approximate time from frame processing
    # YOLO result does not directly provide frame number,
    # so we maintain it manually below.


    # =====================================================
    # DETECTIONS
    # =====================================================

    if result.boxes is None or result.boxes.id is None:
        cv2.line(
            frame,
            (0, LINE_Y),
            (W, LINE_Y),
            (0, 255, 255),
            3
        )

        cv2.imshow(
            "Car Tracking & Counting",
            frame
        )

        if cv2.waitKey(1) & 0xFF == 27:
            break

        continue


    boxes = result.boxes.xyxy.cpu().numpy()
    ids = result.boxes.id.cpu().numpy().astype(int)


    # =====================================================
    # DRAW COUNTING LINE
    # =====================================================

    cv2.line(
        frame,
        (0, LINE_Y),
        (W, LINE_Y),
        (0, 255, 255),
        3
    )

    cv2.putText(
        frame,
        "COUNTING LINE",
        (20, LINE_Y - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )


    # =====================================================
    # PROCESS EVERY CAR
    # =====================================================

    for box, track_id in zip(boxes, ids):

        x1, y1, x2, y2 = map(int, box)

        # Center point
        center_x = int((x1 + x2) / 2)
        center_y = int((y1 + y2) / 2)


        # =================================================
        # CURRENT FRAME TIME
        # =================================================

        # Get actual video position in milliseconds
        # from the video capture is not available here,
        # so estimate using YOLO stream frame counter.
        #
        # We use an internal frame counter below.
        # =================================================


        # =================================================
        # FIRST TIME SEEING THIS CAR
        # =================================================

        if track_id not in previous_positions:

            previous_positions[track_id] = center_y

            car_events[track_id] = {
                "status": "NOT_CROSSED",
                "time": "--:--:--"
            }


        previous_y = previous_positions[track_id]


        # =================================================
        # CHECK LINE CROSSING
        # =================================================

        # TOP -> BOTTOM = IN
        if previous_y < LINE_Y and center_y >= LINE_Y:

            if car_events[track_id]["status"] == "NOT_CROSSED":

                cars_in += 1

                # Current video time
                # Using current frame count
                crossing_time = format_time(
                    frame_counter / FPS
                )

                car_events[track_id] = {
                    "status": "IN",
                    "time": crossing_time
                }


        # BOTTOM -> TOP = OUT
        elif previous_y > LINE_Y and center_y <= LINE_Y:

            if car_events[track_id]["status"] == "NOT_CROSSED":

                cars_out += 1

                crossing_time = format_time(
                    frame_counter / FPS
                )

                car_events[track_id] = {
                    "status": "OUT",
                    "time": crossing_time
                }


        # Update previous position
        previous_positions[track_id] = center_y


        # =================================================
        # DRAW BOUNDING BOX
        # =================================================

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )


        # =================================================
        # LABEL ABOVE BOUNDING BOX
        # =================================================

        if track_id in car_events:

            status = car_events[track_id]["status"]
            crossing_time = car_events[track_id]["time"]

        else:

            status = "TRACKING"
            crossing_time = "--:--:--"


        if status == "NOT_CROSSED":

            label = f"Car ID: {track_id}"

        else:

            label = (
                f"Car ID: {track_id} | "
                f"{status} {crossing_time}"
            )


        # Label background
        (text_w, text_h), baseline = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            2
        )

        label_y = max(y1 - 10, text_h + 10)

        cv2.rectangle(
            frame,
            (x1, label_y - text_h - 8),
            (x1 + text_w + 5, label_y + baseline - 5),
            (0, 0, 0),
            -1
        )


        # Text
        cv2.putText(
            frame,
            label,
            (x1 + 2, label_y - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2
        )


        # =================================================
        # DRAW CENTER POINT
        # =================================================

        cv2.circle(
            frame,
            (center_x, center_y),
            4,
            (0, 0, 255),
            -1
        )


    # =====================================================
    # DISPLAY TOTAL COUNTS
    # =====================================================

    cv2.putText(
        frame,
        f"Cars IN  : {cars_in}",
        (30, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Cars OUT : {cars_out}",
        (30, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2
    )


    # =====================================================
    # DISPLAY VIDEO TIME
    # =====================================================

    current_time = format_time(
        frame_counter / FPS
    )

    cv2.putText(
        frame,
        f"Video Time: {current_time}",
        (W - 300, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )


    # =====================================================
    # SHOW
    # =====================================================

    cv2.imshow(
        "Car Tracking & Counting",
        frame
    )


    # ESC
    if cv2.waitKey(1) & 0xFF == 27:
        break


# =========================================================
# CLOSE
# =========================================================

cv2.destroyAllWindows()

print("\n========== FINAL RESULT ==========")
print("Cars IN :", cars_in)
print("Cars OUT:", cars_out)
print("==================================")