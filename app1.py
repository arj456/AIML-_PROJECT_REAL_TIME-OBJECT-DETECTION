import cv2
import os
import getpass
from dotenv import load_dotenv
from ultralytics import YOLO
from datetime import datetime

load_dotenv()
PASSWORD = os.getenv("APP_PASSWORD")

user_password = getpass.getpass("Enter Password: ")

if user_password != PASSWORD:
    print("Wrong Password!")
    exit()

print("Password Correct!")
# =========================================================
# 1. LOAD YOLO MODEL
# =========================================================

model = YOLO("yolov8s.pt")

# Faster option:
# model = YOLO("yolov8n.pt")


# =========================================================
# 2. MULTIPLE VIDEO FILES
# =========================================================

VIDEO_PATHS = [
    "highway_car.mp4",
    "highway_car2.mp4"

]


# =========================================================
# 3. OBJECT CLASSES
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
# 4. COLOUR SETTINGS
# OpenCV uses BGR format
# =========================================================

BOX_COLOR = (0, 255, 0)             # Green
COUNTING_LINE_COLOR = (0, 0, 255)  # Red
EVENT_TEXT_COLOR = (0, 255, 255)   # Yellow
NORMAL_TEXT_COLOR = (255, 0, 255) # PINK
CENTER_POINT_COLOR = (255, 0, 0)   # Blue
BLACK = (0, 0, 0)


# =========================================================
# 5. VIDEO TIME FUNCTION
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
# 6. PROCESS ONE VIDEO
# =========================================================

def process_video(VIDEO_PATH):

    print("\n")
    print("==============================================")
    print("PROCESSING VIDEO")
    print("==============================================")
    print("Video:", VIDEO_PATH)


    # =====================================================
    # OPEN VIDEO
    # =====================================================

    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():

        print("ERROR: Cannot open video.")
        print("Skipping:", VIDEO_PATH)

        return


    # =====================================================
    # GET VIDEO INFORMATION
    # =====================================================

    FPS = cap.get(
        cv2.CAP_PROP_FPS
    )

    TOTAL_FRAMES = int(
        cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
    )

    W = int(
        cap.get(
            cv2.CAP_PROP_FRAME_WIDTH
        )
    )

    H = int(
        cap.get(
            cv2.CAP_PROP_FRAME_HEIGHT
        )
    )


    # =====================================================
    # SAFETY CHECK
    # =====================================================

    if FPS <= 0:

        FPS = 30.0


    DURATION = TOTAL_FRAMES / FPS


    # =====================================================
    # PRINT VIDEO INFORMATION
    # =====================================================

    print("----------------------------------------------")
    print("Width       :", W)
    print("Height      :", H)
    print("FPS         :", round(FPS, 2))
    print("Total Frame :", TOTAL_FRAMES)
    print("Duration    :", round(DURATION, 2), "seconds")
    print("----------------------------------------------")


    # =====================================================
    # CLOSE CAP
    #
    # YOLO will open the video itself during tracking.
    # We only used cap for video information.
    # =====================================================

    cap.release()


    # =====================================================
    # COUNTING LINE
    # =====================================================

    LINE_Y = H // 2


    # =====================================================
    # COUNTS
    # =====================================================

    counts_in = {

        name: 0
        for name in CLASS_NAMES.values()

    }


    counts_out = {

        name: 0
        for name in CLASS_NAMES.values()

    }


    # =====================================================
    # TRACKING DATA
    # =====================================================

    previous_positions = {}

    object_events = {}


    # =====================================================
    # WINDOW
    # =====================================================

    WINDOW_NAME = (
        "AI Object Tracking & Counting"
    )


    cv2.namedWindow(
        WINDOW_NAME,
        cv2.WINDOW_NORMAL
    )


    cv2.resizeWindow(
        WINDOW_NAME,
        1400,
        800
    )


    # =====================================================
    # FRAME COUNTER
    # =====================================================

    frame_counter = 0


    # =====================================================
    # YOLO TRACKING
    # =====================================================

    for result in model.track(

        source=VIDEO_PATH,

        stream=True,

        classes=[
            0,
            1,
            2,
            3,
            5,
            7
        ],

        imgsz=640,

        persist=False,

        tracker="bytetrack.yaml"

    ):


        # =================================================
        # CURRENT FRAME
        # =================================================

        frame = result.orig_img

        frame_counter += 1


        # =================================================
        # VIDEO TIME
        # =================================================

        video_seconds = (
            frame_counter / FPS
        )

        video_time = format_time(
            video_seconds
        )


        # =================================================
        # CURRENT REAL TIME
        # =================================================

        real_time = datetime.now().strftime(
            "%H:%M:%S"
        )


        # =================================================
        # COUNTING LINE
        # =================================================

        cv2.line(

            frame,

            (0, LINE_Y),

            (W, LINE_Y),

            COUNTING_LINE_COLOR,

            3

        )


        cv2.putText(

            frame,

            "COUNTING LINE",

            (20, LINE_Y - 10),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.7,

            COUNTING_LINE_COLOR,

            2

        )


        # =================================================
        # GET DETECTIONS
        # =================================================

        if (

            result.boxes is not None

            and result.boxes.id is not None

        ):


            # =============================================
            # BOXES
            # =============================================

            boxes = (
                result.boxes.xyxy
                .cpu()
                .numpy()
            )


            # =============================================
            # TRACK IDS
            # =============================================

            track_ids = (
                result.boxes.id
                .cpu()
                .numpy()
                .astype(int)
            )


            # =============================================
            # CLASS IDS
            # =============================================

            class_ids = (
                result.boxes.cls
                .cpu()
                .numpy()
                .astype(int)
            )


            # =============================================
            # PROCESS EVERY OBJECT
            # =============================================

            for box, track_id, class_id in zip(

                boxes,

                track_ids,

                class_ids

            ):


                # =========================================
                # OBJECT NAME
                # =========================================

                object_name = CLASS_NAMES.get(

                    class_id,

                    "Unknown"

                )


                # =========================================
                # BOX COORDINATES
                # =========================================

                x1, y1, x2, y2 = map(
                    int,
                    box
                )


                # =========================================
                # CENTER POINT
                # =========================================

                center_x = int(
                    (x1 + x2) / 2
                )

                center_y = int(
                    (y1 + y2) / 2
                )


                # =========================================
                # NEW OBJECT
                # =========================================

                if track_id not in previous_positions:


                    previous_positions[
                        track_id
                    ] = center_y


                    object_events[
                        track_id
                    ] = {

                        "class":
                            object_name,

                        "status":
                            "TRACKING",

                        "video_time":
                            "--:--:--",

                        "real_time":
                            "--:--:--"

                    }


                # =========================================
                # PREVIOUS POSITION
                # =========================================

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

                            "class":
                                object_name,

                            "status":
                                "IN",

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

                            "class":
                                object_name,

                            "status":
                                "OUT",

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
                # DRAW BOUNDING BOX
                # =================================================

                cv2.rectangle(

                    frame,

                    (x1, y1),

                    (x2, y2),

                    BOX_COLOR,

                    2

                )


                # =================================================
                # GET EVENT INFORMATION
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
                # CREATE LABEL
                # =================================================

                if status == "TRACKING":


                    label = (

                        f"{object_name} "

                        f"ID:{track_id}"

                    )


                    text_color = (
                        NORMAL_TEXT_COLOR
                    )


                else:


                    label = (

                        f"{object_name} "

                        f"ID:{track_id} "

                        f"{status} "

                        f"V:{event_video_time} "

                        f"C:{event_real_time}"

                    )


                    text_color = (
                        EVENT_TEXT_COLOR
                    )


                # =================================================
                # LABEL SIZE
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


                # =================================================
                # LABEL POSITION
                # =================================================

                label_y = max(

                    y1 - 10,

                    text_h + 10

                )


                # =================================================
                # LABEL BACKGROUND
                # =================================================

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

                    BLACK,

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

                    text_color,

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

                    CENTER_POINT_COLOR,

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

            EVENT_TEXT_COLOR,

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

                NORMAL_TEXT_COLOR,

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

            NORMAL_TEXT_COLOR,

            2

        )


        # =====================================================
        # CURRENT TIME
        # =====================================================

        cv2.putText(

            frame,

            f"Current Time: {real_time}",

            (W - 310, 65),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.65,

            NORMAL_TEXT_COLOR,

            2

        )


        # =====================================================
        # VIDEO NAME
        # =====================================================

        cv2.putText(

            frame,

            f"Video: {VIDEO_PATH}",

            (20, H - 20),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.55,

            NORMAL_TEXT_COLOR,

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
        # ESC = STOP EVERYTHING
        # =====================================================

        key = cv2.waitKey(1) & 0xFF


        if key == 27:

            cv2.destroyAllWindows()

            return


    # =====================================================
    # FINAL RESULT FOR THIS VIDEO
    # =====================================================

    print("\n")
    print("==============================================")
    print("FINAL RESULT")
    print("==============================================")

    print("Video:", VIDEO_PATH)

    print("----------------------------------------------")


    for object_name in CLASS_NAMES.values():

        print(

            f"{object_name:<12}"

            f" IN: {counts_in[object_name]:<5}"

            f" OUT: {counts_out[object_name]}"

        )


    print("==============================================")


    # =====================================================
    # CLOSE WINDOW
    # =====================================================

    cv2.destroyAllWindows()


# =========================================================
# 7. PROCESS ALL VIDEOS
# =========================================================

for VIDEO_PATH in VIDEO_PATHS:

    process_video(
        VIDEO_PATH
    )


# =========================================================
# 8. ALL VIDEOS COMPLETED
# =========================================================

cv2.destroyAllWindows()


print("\n")
print("==============================================")
print("ALL VIDEOS PROCESSED SUCCESSFULLY")
print("==============================================")