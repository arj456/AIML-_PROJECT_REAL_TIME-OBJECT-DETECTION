import cv2
from ultralytics import YOLO
from datetime import datetime


# =========================================================
# 1. LOAD YOLO MODEL
# =========================================================

model = YOLO("yolov8s.pt")

# Faster option:
# model = YOLO("yolov8n.pt")


# =========================================================
# 2. MULTIPLE VIDEO NAMES
# =========================================================

VIDEO_PATHS = [

    "CCTV FOOTAGE HIGHWAY 1.mp4",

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
# 4. VIDEO TIME FUNCTION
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
# 5. PROCESS ONE VIDEO
# =========================================================

def process_video(VIDEO_PATH):

    # =====================================================
    # 5.1 OPEN VIDEO
    # =====================================================

    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():

        print(
            "\nERROR: Cannot open video:",
            VIDEO_PATH
        )

        return


    # =====================================================
    # 5.2 GET VIDEO INFORMATION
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
    # 5.3 SAFETY CHECK
    # =====================================================

    if FPS <= 0:

        FPS = 30.0


    DURATION = (
        TOTAL_FRAMES / FPS
    )


    # =====================================================
    # 5.4 PRINT VIDEO INFORMATION
    # =====================================================

    print("\n")
    print("==============================================")
    print("             VIDEO INFORMATION")
    print("==============================================")

    print(
        "Video       :",
        VIDEO_PATH
    )

    print(
        "Width       :",
        W
    )

    print(
        "Height      :",
        H
    )

    print(
        "FPS         :",
        FPS
    )

    print(
        "Total Frame :",
        TOTAL_FRAMES
    )

    print(
        "Duration    :",
        round(DURATION, 2),
        "seconds"
    )

    print("==============================================")


    # =====================================================
    # 6. COUNTING LINE
    # =====================================================

    LINE_Y = H // 2


    # =====================================================
    # 7. RESET COUNTS FOR CURRENT VIDEO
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
    # 8. TRACKING DATA
    # =====================================================

    previous_positions = {}

    object_events = {}


    # =====================================================
    # 9. WINDOW
    # =====================================================

    WINDOW_NAME = (
        "AI Object Tracking & Counting"
    )

    cv2.namedWindow(
        WINDOW_NAME,
        cv2.WINDOW_NORMAL
    )


    SCREEN_W = 1400
    SCREEN_H = 800

    cv2.resizeWindow(
        WINDOW_NAME,
        SCREEN_W,
        SCREEN_H
    )


    # =====================================================
    # 10. FRAME COUNTER
    # =====================================================

    frame_counter = 0


    # =====================================================
    # 11. YOLO TRACKING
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
        # 11.1 CURRENT FRAME
        # =================================================

        frame = result.orig_img

        frame_counter += 1


        # =================================================
        # 11.2 VIDEO TIME
        # =================================================

        video_seconds = (
            frame_counter / FPS
        )

        video_time = format_time(
            video_seconds
        )


        # =================================================
        # 11.3 REAL CURRENT TIME
        # =================================================

        real_time = datetime.now().strftime(
            "%H:%M:%S"
        )


        # =================================================
        # 11.4 COUNTING LINE
        # =================================================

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

            (
                20,
                LINE_Y - 10
            ),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.7,

            (0, 255, 255),

            2

        )


        # =================================================
        # 11.5 GET DETECTIONS
        # =================================================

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
            # 11.6 PROCESS EVERY OBJECT
            # =================================================

            for (

                box,
                track_id,
                class_id

            ) in zip(

                boxes,
                track_ids,
                class_ids

            ):

                object_name = CLASS_NAMES.get(

                    class_id,

                    "Unknown"

                )


                # =================================================
                # 11.7 BOX COORDINATES
                # =================================================

                x1, y1, x2, y2 = map(
                    int,
                    box
                )


                # =================================================
                # 11.8 CENTER POINT
                # =================================================

                center_x = int(
                    (x1 + x2) / 2
                )

                center_y = int(
                    (y1 + y2) / 2
                )


                # =================================================
                # 11.9 NEW OBJECT
                # =================================================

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


                previous_y = previous_positions[
                    track_id
                ]


                # =================================================
                # 11.10 TOP -> BOTTOM = IN
                # =================================================

                if (

                    previous_y < LINE_Y

                    and center_y >= LINE_Y

                ):

                    if (

                        object_events[
                            track_id
                        ]["status"]

                        == "TRACKING"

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
                # 11.11 BOTTOM -> TOP = OUT
                # =================================================

                elif (

                    previous_y > LINE_Y

                    and center_y <= LINE_Y

                ):

                    if (

                        object_events[
                            track_id
                        ]["status"]

                        == "TRACKING"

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
                # 11.12 UPDATE POSITION
                # =================================================

                previous_positions[
                    track_id
                ] = center_y


                # =================================================
                # 11.13 DRAW BOUNDING BOX
                # =================================================

                cv2.rectangle(

                    frame,

                    (
                        x1,
                        y1
                    ),

                    (
                        x2,
                        y2
                    ),

                    (0, 255, 0),

                    2

                )


                # =================================================
                # 11.14 EVENT INFORMATION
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
                # 11.15 LABEL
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
                # 11.16 LABEL SIZE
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


                # =================================================
                # 11.17 LABEL BACKGROUND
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

                    (0, 0, 0),

                    -1

                )


                # =================================================
                # 11.18 LABEL TEXT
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
                # 11.19 CENTER POINT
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
        # 12. LIVE COUNT PANEL
        # =====================================================

        panel_y = 35


        cv2.putText(

            frame,

            "LIVE OBJECT COUNT",

            (
                20,
                panel_y
            ),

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

                (
                    20,
                    panel_y
                ),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.50,

                (255, 255, 255),

                2

            )


            panel_y += 25


        # =====================================================
        # 13. VIDEO TIME
        # =====================================================

        cv2.putText(

            frame,

            f"Video Time: {video_time}",

            (
                W - 310,
                35
            ),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.65,

            (255, 255, 255),

            2

        )


        # =====================================================
        # 14. REAL CURRENT TIME
        # =====================================================

        cv2.putText(

            frame,

            f"Current Time: {real_time}",

            (
                W - 310,
                65
            ),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.65,

            (255, 255, 255),

            2

        )


        # =====================================================
        # 15. DISPLAY VIDEO
        # =====================================================

        cv2.imshow(

            WINDOW_NAME,

            frame

        )


        # =====================================================
        # 16. ESC = STOP
        # =====================================================

        if cv2.waitKey(1) & 0xFF == 27:

            cap.release()

            cv2.destroyAllWindows()

            return


    # =====================================================
    # 17. CLOSE CURRENT VIDEO
    # =====================================================

    cap.release()

    cv2.destroyAllWindows()


    # =====================================================
    # 18. FINAL RESULT FOR CURRENT VIDEO
    # =====================================================

    print("\n")

    print("==============================================")
    print("             FINAL RESULT")
    print("==============================================")

    print(
        "Video:",
        VIDEO_PATH
    )

    print("==============================================")


    for object_name in CLASS_NAMES.values():

        print(

            f"{object_name:<12}"

            f" IN: {counts_in[object_name]:<5}"

            f" OUT: {counts_out[object_name]}"

        )


    print("==============================================")



# =========================================================
# 19. RUN ALL VIDEOS ONE BY ONE
# =========================================================

for VIDEO_PATH in VIDEO_PATHS:

    print("\n")

    print("##############################################")

    print(
        "STARTING VIDEO:",
        VIDEO_PATH
    )

    print("##############################################")


    process_video(VIDEO_PATH)


# =========================================================
# 20. ALL VIDEOS COMPLETED
# =========================================================

print("\n")

print("==============================================")
print("          ALL VIDEOS COMPLETED")
print("==============================================")