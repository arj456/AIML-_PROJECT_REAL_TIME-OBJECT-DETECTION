import os
import csv
import uuid
import cv2

from datetime import datetime
from functools import wraps

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    session,
    flash,
    send_from_directory
)

from werkzeug.utils import secure_filename
from dotenv import load_dotenv
from ultralytics import YOLO


# =====================================================
# 1. CONFIGURATION
# =====================================================

load_dotenv()

app = Flask(__name__)

app.secret_key = os.getenv(
    "FLASK_SECRET_KEY",
    "change-this-secret-key"
)

APP_PASSWORD = os.getenv("APP_PASSWORD")

UPLOAD_FOLDER = "static/uploads"
RESULT_FOLDER = "static/results"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {
    "mp4", "avi", "mov", "mkv"
}


# =====================================================
# 2. LOAD YOLO MODEL
# =====================================================

model = YOLO("yolov8s.pt")


# =====================================================
# 3. OBJECT CLASSES
# =====================================================

CLASS_NAMES = {

    0: "Person",
    1: "Bicycle",
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck"

}

VEHICLE_CLASSES = {
    "Car",
    "Motorcycle",
    "Bus",
    "Truck"
}


# =====================================================
# 4. COLOUR SETTINGS
# =====================================================

BOX_COLOR = (0, 255, 0)
LINE_COLOR = (0, 0, 255)
EVENT_COLOR = (0, 255, 255)
NORMAL_COLOR = (255, 0, 255)
CENTER_COLOR = (255, 0, 0)
BLACK = (0, 0, 0)


# =====================================================
# 5. LOGIN PROTECTION
# =====================================================

def login_required(function):

    @wraps(function)
    def wrapper(*args, **kwargs):

        if not session.get("logged_in"):

            return redirect(
                url_for("login")
            )

        return function(*args, **kwargs)

    return wrapper


# =====================================================
# 6. ALLOWED VIDEO FILES
# =====================================================

def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


# =====================================================
# 7. VIDEO TIME FUNCTION
# =====================================================

def format_time(seconds):

    seconds = max(0, int(seconds))

    hours = seconds // 3600

    minutes = (seconds % 3600) // 60

    secs = seconds % 60

    return (
        f"{hours:02d}:"
        f"{minutes:02d}:"
        f"{secs:02d}"
    )


# =====================================================
# 8. PROCESS VIDEO
# =====================================================

def process_video(video_path, original_name, job_id):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():

        raise RuntimeError(
            "Cannot open video: " + original_name
        )

    FPS = cap.get(cv2.CAP_PROP_FPS) or 30.0

    TOTAL_FRAMES = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    W = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    H = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    cap.release()

    if W <= 0 or H <= 0:

        raise RuntimeError("Invalid video dimensions")

    LINE_Y = H // 2

    # =================================================
    # COUNTS
    # =================================================

    counts_in = {
        name: 0 for name in CLASS_NAMES.values()
    }

    counts_out = {
        name: 0 for name in CLASS_NAMES.values()
    }

    previous_positions = {}

    object_events = {}

    event_rows = []

    # =================================================
    # OUTPUT VIDEO
    # =================================================

    output_name = (
        f"{job_id}_"
        f"{secure_filename(os.path.splitext(original_name)[0])}"
        f"_annotated.mp4"
    )

    output_path = os.path.join(
        RESULT_FOLDER,
        output_name
    )

    writer = cv2.VideoWriter(

        output_path,

        cv2.VideoWriter_fourcc(*"mp4v"),

        FPS,

        (W, H)

    )

    if not writer.isOpened():

        raise RuntimeError(
            "Cannot create output video"
        )

    frame_counter = 0

    try:

        # =============================================
        # YOLO TRACKING
        # =============================================

        for result in model.track(

            source=video_path,

            stream=True,

            classes=list(CLASS_NAMES.keys()),

            imgsz=640,

            persist=False,

            tracker="bytetrack.yaml",

            verbose=False

        ):

            frame = result.orig_img.copy()

            frame_counter += 1

            video_time = format_time(
                frame_counter / FPS
            )

            real_time = datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            )

            # =========================================
            # COUNTING LINE
            # =========================================

            cv2.line(

                frame,

                (0, LINE_Y),

                (W, LINE_Y),

                LINE_COLOR,

                3

            )

            cv2.putText(

                frame,

                "COUNTING LINE",

                (15, max(25, LINE_Y - 10)),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.65,

                LINE_COLOR,

                2

            )

            # =========================================
            # DETECTIONS
            # =========================================

            if (

                result.boxes is not None

                and result.boxes.id is not None

            ):

                boxes = (
                    result.boxes.xyxy.cpu().numpy()
                )

                track_ids = (
                    result.boxes.id.cpu()
                    .numpy()
                    .astype(int)
                )

                class_ids = (
                    result.boxes.cls.cpu()
                    .numpy()
                    .astype(int)
                )

                # =====================================
                # PROCESS OBJECTS
                # =====================================

                for box, track_id, class_id in zip(

                    boxes,

                    track_ids,

                    class_ids

                ):

                    object_name = CLASS_NAMES.get(
                        int(class_id),
                        "Unknown"
                    )

                    x1, y1, x2, y2 = map(
                        int,
                        box
                    )

                    center_x = (x1 + x2) // 2

                    center_y = (y1 + y2) // 2

                    # =================================
                    # NEW OBJECT
                    # =================================

                    if track_id not in previous_positions:

                        previous_positions[track_id] = center_y

                        object_events[track_id] = {

                            "class": object_name,

                            "status": "TRACKING"

                        }

                    previous_y = previous_positions[
                        track_id
                    ]

                    status = object_events[
                        track_id
                    ]["status"]

                    direction = None

                    # =================================
                    # TOP TO BOTTOM = IN
                    # =================================

                    if status == "TRACKING":

                        if (
                            previous_y < LINE_Y
                            and center_y >= LINE_Y
                        ):

                            direction = "IN"

                        # =============================
                        # BOTTOM TO TOP = OUT
                        # =============================

                        elif (
                            previous_y > LINE_Y
                            and center_y <= LINE_Y
                        ):

                            direction = "OUT"

                    # =================================
                    # REGISTER EVENT
                    # =================================

                    if direction:

                        if direction == "IN":

                            counts_in[object_name] += 1

                        else:

                            counts_out[object_name] += 1

                        object_events[track_id][
                            "status"
                        ] = direction

                        event_rows.append({

                            "video": original_name,

                            "track_id": track_id,

                            "object": object_name,

                            "direction": direction,

                            "video_time": video_time,

                            "recorded_at": real_time

                        })

                    previous_positions[track_id] = center_y

                    # =================================
                    # DRAW BOX
                    # =================================

                    cv2.rectangle(

                        frame,

                        (x1, y1),

                        (x2, y2),

                        BOX_COLOR,

                        2

                    )

                    status = object_events[
                        track_id
                    ]["status"]

                    text_color = (
                        EVENT_COLOR
                        if status != "TRACKING"
                        else NORMAL_COLOR
                    )

                    label = (
                        f"{object_name} "
                        f"ID:{track_id} "
                        f"{status}"
                    )

                    cv2.putText(

                        frame,

                        label,

                        (x1, max(20, y1 - 8)),

                        cv2.FONT_HERSHEY_SIMPLEX,

                        0.5,

                        text_color,

                        2

                    )

                    cv2.circle(

                        frame,

                        (center_x, center_y),

                        4,

                        CENTER_COLOR,

                        -1

                    )

            # =========================================
            # LIVE COUNT PANEL ON VIDEO
            # =========================================

            panel_y = 28

            cv2.putText(

                frame,

                "LIVE OBJECT COUNT",

                (15, panel_y),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.65,

                EVENT_COLOR,

                2

            )

            panel_y += 25

            for name in CLASS_NAMES.values():

                text = (

                    f"{name}: "

                    f"IN {counts_in[name]} "

                    f"| OUT {counts_out[name]}"

                )

                cv2.putText(

                    frame,

                    text,

                    (15, panel_y),

                    cv2.FONT_HERSHEY_SIMPLEX,

                    0.45,

                    NORMAL_COLOR,

                    1

                )

                panel_y += 20

            # =========================================
            # VIDEO TIME
            # =========================================

            cv2.putText(

                frame,

                f"Video Time: {video_time}",

                (max(10, W - 260), 28),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.55,

                NORMAL_COLOR,

                2

            )

            # =========================================
            # WRITE FRAME
            # =========================================

            writer.write(frame)

    finally:

        writer.release()

    # =================================================
    # FINAL RESULT
    # =================================================

    total_in = sum(counts_in.values())

    total_out = sum(counts_out.values())

    vehicle_in = sum(
        counts_in[n] for n in VEHICLE_CLASSES
    )

    vehicle_out = sum(
        counts_out[n] for n in VEHICLE_CLASSES
    )

    return {

        "video": original_name,

        "output_video": output_name,

        "fps": round(FPS, 2),

        "frames": TOTAL_FRAMES,

        "duration": format_time(
            TOTAL_FRAMES / FPS
        ),

        "counts_in": counts_in,

        "counts_out": counts_out,

        "total_in": total_in,

        "total_out": total_out,

        "vehicle_in": vehicle_in,

        "vehicle_out": vehicle_out,

        "events": event_rows

    }


# =====================================================
# 9. GENERATE CSV REPORT
# =====================================================

def generate_report(job_id, results):

    summary_name = f"{job_id}_summary.csv"

    events_name = f"{job_id}_events.csv"

    summary_path = os.path.join(
        RESULT_FOLDER,
        summary_name
    )

    events_path = os.path.join(
        RESULT_FOLDER,
        events_name
    )

    # =============================================
    # SUMMARY REPORT
    # =============================================

    with open(
        summary_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([

            "Video",

            "Object",

            "IN",

            "OUT"

        ])

        for item in results:

            for name in CLASS_NAMES.values():

                writer.writerow([

                    item["video"],

                    name,

                    item["counts_in"][name],

                    item["counts_out"][name]

                ])

            writer.writerow([

                item["video"],

                "TOTAL VEHICLES",

                item["vehicle_in"],

                item["vehicle_out"]

            ])

    # =============================================
    # EVENT REPORT
    # =============================================

    with open(
        events_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        fields = [

            "video",

            "track_id",

            "object",

            "direction",

            "video_time",

            "recorded_at"

        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()

        for item in results:

            writer.writerows(
                item["events"]
            )

    return summary_name, events_name


# =====================================================
# 10. LOGIN PAGE
# =====================================================

@app.route("/login", methods=["GET", "POST"])
def login():

    if not APP_PASSWORD:

        return "APP_PASSWORD missing in .env file", 500

    if request.method == "POST":

        password = request.form.get(
            "password",
            ""
        )

        if password == APP_PASSWORD:

            session["logged_in"] = True

            return redirect(
                url_for("home")
            )

        flash("Wrong Password!")

    return render_template(
        "index.html",
        logged_in=False
    )


# =====================================================
# 11. HOME DASHBOARD
# =====================================================

@app.route("/")
@login_required
def home():

    return render_template(
        "index.html",
        logged_in=True
    )


# =====================================================
# 12. LOGOUT
# =====================================================

@app.route("/logout")
def logout():

    session.clear()

    return redirect(
        url_for("login")
    )


# =====================================================
# 13. UPLOAD AND PROCESS VIDEOS
# =====================================================

@app.route("/process", methods=["POST"])
@login_required
def process():

    files = request.files.getlist("videos")

    files = [
        f for f in files
        if f and f.filename
    ]

    if not files:

        flash("Please upload a video.")

        return redirect(
            url_for("home")
        )

    job_id = uuid.uuid4().hex[:10]

    results = []

    errors = []

    for uploaded in files:

        if not allowed_file(uploaded.filename):

            errors.append(
                uploaded.filename + ": Invalid format"
            )

            continue

        original_name = secure_filename(
            uploaded.filename
        )

        saved_name = (
            f"{job_id}_"
            f"{uuid.uuid4().hex[:6]}_"
            f"{original_name}"
        )

        saved_path = os.path.join(
            UPLOAD_FOLDER,
            saved_name
        )

        uploaded.save(saved_path)

        try:

            result = process_video(

                saved_path,

                original_name,

                job_id

            )

            results.append(result)

        except Exception as error:

            errors.append(
                f"{original_name}: {error}"
            )

    if not results:

        return render_template(

            "index.html",

            logged_in=True,

            errors=errors

        )

    # =============================================
    # GENERATE REPORT
    # =============================================

    summary_file, events_file = generate_report(
        job_id,
        results
    )

    totals = {

        "vehicle_in": sum(
            r["vehicle_in"] for r in results
        ),

        "vehicle_out": sum(
            r["vehicle_out"] for r in results
        ),

        "car_in": sum(
            r["counts_in"]["Car"] for r in results
        ),

        "car_out": sum(
            r["counts_out"]["Car"] for r in results
        ),

        "all_in": sum(
            r["total_in"] for r in results
        ),

        "all_out": sum(
            r["total_out"] for r in results
        )

    }

    return render_template(

        "index.html",

        logged_in=True,

        results=results,

        totals=totals,

        summary_file=summary_file,

        events_file=events_file,

        errors=errors

    )


# =====================================================
# 14. DOWNLOAD REPORT / VIDEO
# =====================================================

@app.route("/download/<path:filename>")
@login_required
def download(filename):

    return send_from_directory(

        RESULT_FOLDER,

        filename,

        as_attachment=True

    )


# =====================================================
# 15. VIEW PROCESSED VIDEO
# =====================================================

@app.route("/view/<path:filename>")
@login_required
def view_video(filename):

    return send_from_directory(

        RESULT_FOLDER,

        filename,

        as_attachment=False

    )


# =====================================================
# 16. RUN WEBSITE
# =====================================================

if __name__ == "__main__":

    app.run(

        host="0.0.0.0",

        port=5000,

        debug=False

    )