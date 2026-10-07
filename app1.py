import cv2
from ultralytics import YOLO
from datetime import datetime


# =========================================================
# 1. LOAD YOLO MODEL
# =========================================================

model = YOLO("yolov8s.pt")
# Faster:
# model = YOLO("yolov8n.pt")


# =========================================================
# 2. MULTIPLE VIDEO NAME
# =========================================================

VIDEO_PATH = [
    "CCTV FOOTAGE  HIGHWAY 1.mp4",
    "highway_car.mp4",
    "highway_car2.mp4"
]
#=========================================================
#*PROCESS ONE VIDEO
def process_video(VIDEO_PATH):
# =========================================================
# 3. OPEN VIDEO
# ========================================================
    cap = cv2.VideoCapture(VIDEO_PATH)
    
    if not cap.isOpened():
        print("ERROR: Cannot open video.",VIDEO_PATH)
        return

# =========================================================
# 4. GET VIDEO INFORMATION AUTOMATICALLY
# =========================================================

FPS = cap.get(cv2.CAP_PROP_FPS)

TOTAL_FRAMES = int(
    cap.get(cv2.CAP_PROP_FRAME_COUNT)
)

W = int(
    cap.get(cv2.CAP_PROP_FRAME_WIDTH)
)

H = int(
    cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
)


# Safety check
if FPS <= 0:
    FPS = 30.0


DURATION = TOTAL_FRAMES / FPS


print("\n======================================")
print("        VIDEO INFORMATION")
print("======================================")

print("Video       :", VIDEO_PATH)
print("Width       :", W)
print("Height      :", H)
print("FPS         :", FPS)
print("Total Frame :", TOTAL_FRAMES)
print("Duration    :", round(DURATION, 2), "seconds")

print("======================================\n")


# =========================================================
# 5. COUNTING LINE
# =========================================================
# Automatically placed at middle of video

LINE_Y = H // 2


# =========================================================
# 6. OBJECT CLASSES
# =========================================================

CLASS_NAMES = {

    0: "Person",
    1: "Bicycle",
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck"

}


# =========================================================
# 7. COUNTS
# =========================================================

counts_in = {
    name: 0
    for name in CLASS_NAMES.values()
}


counts_out = {
    name: 0
    for name in CLASS_NAMES.values()
}


# =========================================================
# 8. TRACKING DATA
# =========================================================

previous_positions = {}

object_events = {}


# =========================================================
# 9. VIDEO TIME FUNCTION
# =========================================================

def format_time(seconds):

    hours = int(seconds // 3600)

    minutes = int(
        (seconds % 3600) // 60
    )

    secs = int(
        seconds % 60
    )

    return (
        f"{hours:02d}:"
        f"{minutes:02d}:"
        f"{secs:02d}"
    )


# =========================================================
# 10. CREATE LARGE RESIZABLE WINDOW
# =========================================================

WINDOW_NAME = "AI Object Tracking & Counting"

cv2.namedWindow(
    WINDOW_NAME,
    cv2.WINDOW_NORMAL
)


# =========================================================
# 11. MAKE WINDOW LARGE
# =========================================================

# Keep original aspect ratio

SCREEN_W = 1400
SCREEN_H = 800

cv2.resizeWindow(
    WINDOW_NAME,
    SCREEN_W,
    SCREEN_H
)


# =========================================================
# 12. FRAME COUNTER
# =========================================================

frame_counter = 0


# =========================================================
# 13. YOLO TRACKING
# =========================================================

for result in model.track(

        source=VIDEO_PATH,

        stream=True,

        classes=[
            0, 1, 2, 3, 5, 7
        ],

        imgsz=640,

        persist=True,

        tracker="bytetrack.yaml"

    ):

    # =====================================================
    # CURRENT FRAME
    # =====================================================

    frame = result.orig_img

    frame_counter += 1


    # =====================================================
    # VIDEO TIME
    # =====================================================

    video_seconds = (
        frame_counter / FPS
    )

    video_time = format_time(
        video_seconds
    )


    # =====================================================
    # REAL CURRENT TIME
    # =====================================================

    real_time = datetime.now().strftime(
        "%H:%M:%S"
    )


    # =====================================================
    # COUNTING LINE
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
    # GET DETECTIONS
    # =====================================================

    if (

        result.boxes is not None

        and result.boxes.id is not None

    ):

        boxes = (
            result.boxes.xyxy
            .cpu()
            .numpy()
        )


        track_ids = (
            result.boxes.id
            .cpu()
            .numpy()
            .astype(int)
        )


        class_ids = (
            result.boxes.cls
            .cpu()
            .numpy()
            .astype(int)
        )


        # =================================================
        # PROCESS EVERY OBJECT
        # =================================================

        for box, track_id, class_id in zip(

            boxes,

            track_ids,

            class_ids

        ):

            object_name = CLASS_NAMES.get(

                class_id,

                "Unknown"

            )


            # -------------------------------------------------
            # BOX
            # -------------------------------------------------

            x1, y1, x2, y2 = map(
                int,
                box
            )


            # -------------------------------------------------
            # CENTER
            # -------------------------------------------------

            center_x = int(
                (x1 + x2) / 2
            )

            center_y = int(
                (y1 + y2) / 2
            )


            # =================================================
            # NEW OBJECT
            # =================================================

            if track_id not in previous_positions:

                previous_positions[
                    track_id
                ] = center_y


                object_events[
                    track_id
                ] = {

                    "class": object_name,

                    "status": "TRACKING",

                    "video_time": "--:--:--",

                    "real_time": "--:--:--"

                }


            previous_y = previous_positions[
                track_id
            ]


            # =================================================
            # TOP -> BOTTOM = IN
            # =================================================

            if (

                previous_y < LINE_Y

                and center_y >= LINE_Y

            ):

                if (

                    object_events[
                        track_id
                    ]["status"] == "TRACKING"

                ):

                    event_video_time = format_time(
                        frame_counter / FPS
                    )

                    event_real_time = (
                        datetime.now().strftime(
                            "%H:%M:%S"
                        )
                    )


                    counts_in[
                        object_name
                    ] += 1


                    object_events[
                        track_id
                    ] = {

                        "class": object_name,

                        "status": "IN",

                        "video_time":
                            event_video_time,

                        "real_time":
                            event_real_time

                    }


            # =================================================
            # BOTTOM -> TOP = OUT
            # =================================================

            elif (

                previous_y > LINE_Y

                and center_y <= LINE_Y

            ):

                if (

                    object_events[
                        track_id
                    ]["status"] == "TRACKING"

                ):

                    event_video_time = format_time(
                        frame_counter / FPS
                    )

                    event_real_time = (
                        datetime.now().strftime(
                            "%H:%M:%S"
                        )
                    )


                    counts_out[
                        object_name
                    ] += 1


                    object_events[
                        track_id
                    ] = {

                        "class": object_name,

                        "status": "OUT",

                        "video_time":
                            event_video_time,

                        "real_time":
                            event_real_time

                    }


            # =================================================
            # UPDATE POSITION
            # =================================================

            previous_positions[
                track_id
            ] = center_y


            # =================================================
            # DRAW BOX
            # =================================================

            cv2.rectangle(

                frame,

                (x1, y1),

                (x2, y2),

                (0, 255, 0),

                2

            )


            # =================================================
            # EVENT INFORMATION
            # =================================================

            event = object_events[
                track_id
            ]


            status = event[
                "status"
            ]

            event_video_time = event[
                "video_time"
            ]

            event_real_time = event[
                "real_time"
            ]


            # =================================================
            # LABEL
            # =================================================

            if status == "TRACKING":

                label = (

                    f"{object_name} "

                    f"ID:{track_id}"

                )

            else:

                label = (

                    f"{object_name} "

                    f"ID:{track_id} "

                    f"{status} "

                    f"V:{event_video_time} "

                    f"C:{event_real_time}"

                )


            # =================================================
            # LABEL BACKGROUND
            # =================================================

            (
                text_w,
                text_h
            ), baseline = cv2.getTextSize(

                label,

                cv2.FONT_HERSHEY_SIMPLEX,

                0.50,

                2

            )


            label_y = max(

                y1 - 10,

                text_h + 10

            )


            cv2.rectangle(

                frame,

                (
                    x1,
                    label_y - text_h - 8
                ),

                (
                    x1 + text_w + 8,

                    label_y + baseline - 5
                ),

                (0, 0, 0),

                -1

            )


            # =================================================
            # LABEL TEXT
            # =================================================

            cv2.putText(

                frame,

                label,

                (
                    x1 + 3,
                    label_y - 5
                ),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.50,

                (0, 255, 255),

                2

            )


            # =================================================
            # CENTER POINT
            # =================================================

            cv2.circle(

                frame,

                (
                    center_x,
                    center_y
                ),

                4,

                (0, 0, 255),

                -1

            )


    # =====================================================
    # LIVE COUNT PANEL
    # =====================================================

    panel_y = 35


    cv2.putText(

        frame,

        "LIVE OBJECT COUNT",

        (20, panel_y),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.65,

        (0, 255, 255),

        2

    )


    panel_y += 28


    for object_name in CLASS_NAMES.values():

        text = (

            f"{object_name}: "

            f"IN {counts_in[object_name]} "

            f"| OUT {counts_out[object_name]}"

        )


        cv2.putText(

            frame,

            text,

            (20, panel_y),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.50,

            (255, 255, 255),

            2

        )


        panel_y += 25


    # =====================================================
    # VIDEO TIME
    # =====================================================

    cv2.putText(

        frame,

        f"Video Time: {video_time}",

        (W - 310, 35),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.65,

        (255, 255, 255),

        2

    )


    # =====================================================
    # REAL CURRENT TIME
    # =====================================================

    cv2.putText(

        frame,

        f"Current Time: {real_time}",

        (W - 310, 65),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.65,

        (255, 255, 255),

        2

    )


    # =====================================================
    # DISPLAY VIDEO
    # =====================================================

    cv2.imshow(

        WINDOW_NAME,

        frame

    )


    # =====================================================
    # ESC = EXIT
    # =====================================================

    if cv2.waitKey(1) & 0xFF == 27:

        break


# =========================================================
# CLOSE
# =========================================================

cap.release()

cv2.destroyAllWindows()


# =========================================================
# FINAL RESULT
# =========================================================

print("\n")
print("==============================================")
print("             FINAL RESULT")
print("==============================================")


for object_name in CLASS_NAMES.values():

    print(

        f"{object_name:<12}"

        f" IN: {counts_in[object_name]:<5}"

        f" OUT: {counts_out[object_name]}"

    )


print("==============================================")

# =========================================================
# RUN ALL VIDEOS ONE BY ONE
# =========================================================

for VIDEO_PATH in VIDEO_PATHS:

    print("\n")
    print("STARTING VIDEO:", VIDEO_PATH)

    process_video(VIDEO_PATH)


print("\n==============================================")
print("ALL VIDEOS COMPLETED")
print("==============================================")