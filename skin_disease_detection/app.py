import os
import sys
import warnings
import logging
import sqlite3
import secrets
import tempfile

try:
    from dotenv import load_dotenv  # type: ignore
    load_dotenv()
except ImportError:
    def load_dotenv(*args, **kwargs):
        return False

# Suppress noisy C++ TensorFlow logs and warnings in terminal
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
warnings.filterwarnings("ignore")
logging.getLogger("tensorflow").setLevel(logging.ERROR)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(BASE_DIR)

for path_dir in (BASE_DIR, PARENT_DIR):
    if path_dir not in sys.path:
        sys.path.insert(0, path_dir)

from flask import (  # type: ignore
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    session,
    flash,
    jsonify,
    send_from_directory
)

from werkzeug.utils import secure_filename  # type: ignore
from werkzeug.security import generate_password_hash, check_password_hash  # type: ignore

try:
    from .medical_info import get_medical_info  # type: ignore
    from .disease_nlp import correct_disease_name, get_autocomplete_suggestions  # type: ignore
    from .disease_ml_engine import get_ml_engine  # type: ignore
except (ImportError, ValueError):
    try:
        from medical_info import get_medical_info  # type: ignore
        from disease_nlp import correct_disease_name, get_autocomplete_suggestions  # type: ignore
        from disease_ml_engine import get_ml_engine  # type: ignore
    except ImportError:
        from skin_disease_detection.medical_info import get_medical_info  # type: ignore
        from skin_disease_detection.disease_nlp import correct_disease_name, get_autocomplete_suggestions  # type: ignore
        from skin_disease_detection.disease_ml_engine import get_ml_engine  # type: ignore




IS_SERVERLESS = bool(
    os.environ.get("VERCEL")
    or os.environ.get("VERCEL_ENV")
    or os.environ.get("AWS_LAMBDA_FUNCTION_NAME")
    or not os.access(BASE_DIR, os.W_OK)
)
RUNTIME_DIR = os.path.join(tempfile.gettempdir(), "skin_disease_detection") if IS_SERVERLESS else BASE_DIR
os.makedirs(RUNTIME_DIR, exist_ok=True)

STATIC_FOLDER = os.path.join(BASE_DIR, "static")
TEMPLATE_FOLDER = os.path.join(BASE_DIR, "templates")
UPLOAD_FOLDER = os.path.join(RUNTIME_DIR, "uploads") if IS_SERVERLESS else os.path.join(STATIC_FOLDER, "uploads")

IMAGE_EXTENSIONS = {
    "png", "jpg", "jpeg", "webp", "bmp", "gif", "tiff", "tif",
    "jfif", "pjpeg", "pjp", "heic", "heif", "avif"
}
VIDEO_EXTENSIONS = {
    "mp4", "avi", "mov", "mkv", "webm", "3gp", "m4v", "flv", "wmv"
}
ALLOWED_EXTENSIONS = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__, static_folder=STATIC_FOLDER, template_folder=TEMPLATE_FOLDER)

# Configure persistent secret key for sessions
secret_key_file = os.path.join(RUNTIME_DIR, ".secret_key")
if os.environ.get("SECRET_KEY"):
    app.secret_key = os.environ.get("SECRET_KEY")
elif os.path.exists(secret_key_file):
    try:
        with open(secret_key_file, "r", encoding="utf-8") as f:
            app.secret_key = f.read().strip()
    except Exception:
        app.secret_key = "skin_disease_detection_secret_key_2026"
else:
    key = "skin_disease_detection_secret_key_2026" if IS_SERVERLESS else secrets.token_hex(24)
    try:
        with open(secret_key_file, "w", encoding="utf-8") as f:
            f.write(key)
    except Exception:
        pass
    app.secret_key = key

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


@app.route("/static/uploads/<path:filename>")
def serve_uploaded_file(filename):
    """Serves uploaded lesion images from writable UPLOAD_FOLDER (local or serverless /tmp)."""
    target = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    if os.path.exists(target):
        return send_from_directory(app.config["UPLOAD_FOLDER"], filename)
    bundled_uploads = os.path.join(STATIC_FOLDER, "uploads")
    return send_from_directory(bundled_uploads, filename)


# --------------------------------------------------
# Load AI model safely
# --------------------------------------------------

def load_ai_model():
    """
    Locates and loads the AI model and class names.
    Checks candidate locations in both BASE_DIR and PARENT_DIR.
    """
    try:
        import tensorflow as tf  # type: ignore
        import logging
        tf.get_logger().setLevel("ERROR")
        logging.getLogger("tensorflow").setLevel(logging.ERROR)
    except ImportError:
        return None, [], "TensorFlow is not installed in Python environment. Install dependencies using 'pip install -r requirements.txt'."

    model_candidates = [
        os.path.join(BASE_DIR, "model", "skin_disease_model.keras"),
        os.path.join(PARENT_DIR, "model", "skin_disease_model.keras")
    ]
    class_candidates = [
        os.path.join(BASE_DIR, "model", "classes.txt"),
        os.path.join(PARENT_DIR, "model", "classes.txt")
    ]

    model_path = next((p for p in model_candidates if os.path.exists(p) and os.path.getsize(p) > 0), None)
    class_path = next((p for p in class_candidates if os.path.exists(p) and os.path.getsize(p) > 0), None)

    if not model_path or not class_path:
        return None, [], "AI Model or classes file not found (or empty). Please train the model first using train_model.py."

    try:
        with open(class_path, "r", encoding="utf-8") as file:
            class_names = [line.strip() for line in file if line.strip()]

        if not class_names:
            return None, [], "Classes file is empty. Please retrain the model."

        try:
            import keras  # type: ignore
            loaded_model = keras.models.load_model(model_path, compile=False)  # type: ignore
        except Exception:
            loaded_model = tf.keras.models.load_model(model_path, compile=False)  # type: ignore
        return loaded_model, class_names, None

    except Exception as error:
        return None, [], f"Error loading model: {str(error)}"


def _load_class_names_fast():
    class_candidates = [
        os.path.join(BASE_DIR, "model", "classes.txt"),
        os.path.join(PARENT_DIR, "model", "classes.txt")
    ]
    class_path = next((p for p in class_candidates if os.path.exists(p) and os.path.getsize(p) > 0), None)
    if class_path:
        try:
            with open(class_path, "r", encoding="utf-8") as file:
                names = [line.strip() for line in file if line.strip()]
                if names:
                    return names
        except Exception:
            pass
    return []


# Defer heavy TensorFlow / Keras model loading to background warmup so startup is <0.5s
model = None
CLASS_NAMES = _load_class_names_fast()
model_load_error = None

if os.environ.get("WERKZEUG_RUN_MAIN") == "true":
    get_ml_engine()


# --------------------------------------------------
# Database
# --------------------------------------------------

def get_db():
    db_path = os.path.join(RUNTIME_DIR, "skin_disease.db")
    connection = sqlite3.connect(db_path, timeout=10.0)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA journal_mode=WAL;")
    except Exception:
        pass
    return connection


def create_database():
    connection = get_db()
    connection.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
    """)
    connection.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            image TEXT,
            prediction TEXT,
            confidence REAL,
            icd10_code TEXT,
            category TEXT,
            differential_json TEXT,
            scan_uid TEXT,
            image_data TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
    """)
    connection.execute("""
        CREATE TABLE IF NOT EXISTS password_resets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            token_hash TEXT UNIQUE NOT NULL,
            expires_at INTEGER NOT NULL,
            used INTEGER DEFAULT 0,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
    """)

    # Automatic Schema Migration for existing databases
    cursor = connection.cursor()
    cursor.execute("PRAGMA table_info(predictions)")
    existing_cols = [row[1] for row in cursor.fetchall()]

    if "icd10_code" not in existing_cols:
        cursor.execute("ALTER TABLE predictions ADD COLUMN icd10_code TEXT")
    if "category" not in existing_cols:
        cursor.execute("ALTER TABLE predictions ADD COLUMN category TEXT")
    if "differential_json" not in existing_cols:
        cursor.execute("ALTER TABLE predictions ADD COLUMN differential_json TEXT")
    if "scan_uid" not in existing_cols:
        cursor.execute("ALTER TABLE predictions ADD COLUMN scan_uid TEXT")
    if "image_data" not in existing_cols:
        cursor.execute("ALTER TABLE predictions ADD COLUMN image_data TEXT")

    connection.commit()
    connection.close()


create_database()



# --------------------------------------------------
# Helper functions
# --------------------------------------------------

def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def is_video_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in VIDEO_EXTENSIONS
    )


def check_image_quality_pil(pil_img):
    """
    Checks an already-decoded RGB PIL image for skin tissue presence, blurriness,
    and extreme brightness/exposure issues (downscaled for <3ms analysis).
    Works with OpenCV locally and pure NumPy/PIL on serverless platforms.
    """
    try:
        from PIL import Image  # type: ignore
        import numpy as np  # type: ignore

        small = pil_img if pil_img.mode == "RGB" else pil_img.convert("RGB")
        if max(small.size) > 512:
            small = small.copy()
            small.thumbnail((512, 512), Image.Resampling.BILINEAR)

        img_np = np.array(small)
        try:
            import cv2  # type: ignore
            gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)  # type: ignore
            laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())  # type: ignore
            mean_brightness = float(gray.mean())
            ycrcb = cv2.cvtColor(img_np, cv2.COLOR_RGB2YCrCb)  # type: ignore
            skin_mask = cv2.inRange(ycrcb, np.array([0, 133, 77]), np.array([255, 173, 127]))  # type: ignore
            skin_ratio = float(np.mean(skin_mask > 0))
        except ImportError:
            r = img_np[:, :, 0].astype(np.float32)
            g = img_np[:, :, 1].astype(np.float32)
            b = img_np[:, :, 2].astype(np.float32)
            gray = 0.299 * r + 0.587 * g + 0.114 * b
            mean_brightness = float(gray.mean())
            lap = -4.0 * gray[1:-1, 1:-1] + gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:]
            laplacian_var = float(np.var(lap)) if lap.size else 50.0
            cr = (r - gray) * 0.713 + 128.0
            cb = (b - gray) * 0.564 + 128.0
            skin_ratio = float(np.mean((cr >= 133) & (cr <= 173) & (cb >= 77) & (cb <= 127)))

        if skin_ratio < 0.10:
            return "Warning: Uploaded image does not appear to show a skin surface clearly. For best AI diagnostic accuracy, please upload a close-up photo of the affected skin area."
        if laplacian_var < 8.0:
            return "Note: Image appears blurry. For higher AI diagnostic confidence, re-take under sharp focus."
        if mean_brightness < 12.0:
            return "Note: Image is very dark. Re-taking under brighter lighting is recommended."
        if mean_brightness > 245.0:
            return "Note: Image is overexposed. Re-taking under indirect lighting is recommended."
        return None
    except Exception:
        return None


def check_image_quality(image_path):
    """
    Checks image for skin tissue presence, blurriness, and extreme brightness/exposure issues.
    Returns warning message if quality issues detected, else None.
    """
    try:
        from PIL import Image, ImageOps  # type: ignore

        pil_img = Image.open(image_path)
        try:
            pil_img = ImageOps.exif_transpose(pil_img)
        except Exception:
            pass
        return check_image_quality_pil(pil_img.convert("RGB"))
    except Exception:
        return None


def process_video_and_predict(video_path, upload_folder, user_prefix):
    """
    Extracts up to 12 candidate frames across video, scores sharpness on downscaled
    grayscale frames, selects top 3 sharpest keyframes, saves the sharpest keyframe
    as primary thumbnail image, and returns PIL images for inference.
    """
    try:
        import cv2  # type: ignore
        import numpy as np  # type: ignore
        from PIL import Image  # type: ignore
    except ImportError:
        raise RuntimeError("Required library missing (cv2/PIL/numpy). Please install requirements.txt.")

    cap = cv2.VideoCapture(video_path)  # type: ignore
    if not cap.isOpened():
        raise RuntimeError("Could not open video file. Please check video format.")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))  # type: ignore
    if total_frames <= 0:
        cap.release()
        raise RuntimeError("Video file contains no readable frames.")

    num_samples = min(12, total_frames)
    sample_indices = np.linspace(0, total_frames - 1, num_samples, dtype=int)

    frame_candidates = []
    for idx in sample_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))  # type: ignore
        ret, frame = cap.read()
        if ret and frame is not None:
            h, w = frame.shape[:2]
            if w > 320:
                scale = 320.0 / w
                small = cv2.resize(frame, (320, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)  # type: ignore
            else:
                small = frame
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)  # type: ignore
            sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()  # type: ignore
            frame_candidates.append((sharpness, frame))

    cap.release()

    if not frame_candidates:
        raise RuntimeError("Unable to extract clear keyframes from video.")

    frame_candidates.sort(key=lambda x: x[0], reverse=True)
    top_keyframes = [item[1] for item in frame_candidates[:3]]

    primary_frame = top_keyframes[0]
    extracted_filename = f"{user_prefix}_vframe_{os.path.basename(video_path)}.jpg"
    primary_image_path = os.path.join(upload_folder, extracted_filename)
    cv2.imwrite(primary_image_path, primary_frame)  # type: ignore

    pil_images = []
    for frame in top_keyframes:
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # type: ignore
        pil_img = Image.fromarray(rgb_frame)
        pil_images.append(pil_img)

    return extracted_filename, primary_image_path, pil_images


def analyze_skin_lesion_features(pil_img, class_names):
    """
    Computes computer vision clinical feature scores based on color, texture,
    contrast, erythema, melanin, annular ring patterns, and papular spots.
    Returns a normalized probability distribution over class_names.
    """
    try:
        import cv2  # type: ignore
        import numpy as np  # type: ignore

        img_np = np.array(pil_img.convert("RGB"))
        img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)  # type: ignore
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)  # type: ignore
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)  # type: ignore

        # 1. Color Metrics
        mean_r = float(np.mean(img_np[:, :, 0]))
        mean_g = float(np.mean(img_np[:, :, 1]))
        mean_b = float(np.mean(img_np[:, :, 2]))

        # Redness / Erythema index
        erythema_ratio = (mean_r + 1.0) / (mean_g + mean_b + 1.0)

        # Melanin / Darkness index
        mean_luminance = float(np.mean(gray))
        dark_pixel_ratio = float(np.mean(gray < 75))

        # Texture / Roughness / Scale index
        laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())  # type: ignore

        # HSV red hue mask (0-15 and 160-180)
        red_mask1 = cv2.inRange(hsv, np.array([0, 45, 45]), np.array([15, 255, 255]))  # type: ignore
        red_mask2 = cv2.inRange(hsv, np.array([160, 45, 45]), np.array([180, 255, 255]))  # type: ignore
        red_pixel_ratio = float(np.mean((red_mask1 | red_mask2) > 0))

        # Purple / Crimson vascular mask
        purp_mask = cv2.inRange(hsv, np.array([140, 50, 40]), np.array([170, 255, 255]))  # type: ignore
        purple_pixel_ratio = float(np.mean(purp_mask > 0))

        # Papular spot detection (Acne)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)  # type: ignore
        _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)  # type: ignore
        contours, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)  # type: ignore
        small_spots = [c for c in contours if 10 < cv2.contourArea(c) < 350]  # type: ignore
        spot_count = len(small_spots)

        scores = {c: 1.0 for c in class_names}

        for c in class_names:
            c_lower = c.lower()
            if "melanoma" in c_lower and "seborrheic" not in c_lower:
                if dark_pixel_ratio > 0.15 or mean_luminance < 100:
                    scores[c] += 3.5 + dark_pixel_ratio * 5.0
                if laplacian_var > 150:
                    scores[c] += 1.5
            elif "nevus" in c_lower or "mole" in c_lower:
                if 70 < mean_luminance < 140 and dark_pixel_ratio < 0.35:
                    scores[c] += 3.2
            elif "vascular" in c_lower or "angioma" in c_lower:
                if red_pixel_ratio > 0.12 or purple_pixel_ratio > 0.05 or erythema_ratio > 1.25:
                    scores[c] += 4.0 + (red_pixel_ratio + purple_pixel_ratio) * 6.0
            elif "acne" in c_lower:
                if spot_count >= 3 or (red_pixel_ratio > 0.1 and spot_count >= 2):
                    scores[c] += 4.5 + min(spot_count, 10) * 0.4
            elif "psoriasis" in c_lower:
                if laplacian_var > 200 and erythema_ratio > 1.15:
                    scores[c] += 3.8
            elif "eczema" in c_lower:
                if erythema_ratio > 1.1 and 70 < laplacian_var < 180 and spot_count < 3:
                    scores[c] += 3.5
            elif "rosacea" in c_lower:
                if red_pixel_ratio > 0.15 and mean_luminance > 120:
                    scores[c] += 3.5
            elif "ringworm" in c_lower or "tinea" in c_lower:
                if erythema_ratio > 1.1 and 50 < laplacian_var < 300:
                    scores[c] += 3.4
            elif "basal" in c_lower:
                if mean_luminance > 150 and erythema_ratio > 1.05:
                    scores[c] += 3.2
            elif "squamous" in c_lower:
                if laplacian_var > 180 and erythema_ratio > 1.15:
                    scores[c] += 3.5
            elif "actinic" in c_lower:
                if laplacian_var > 140 and erythema_ratio > 1.08:
                    scores[c] += 3.3
            elif "seborrheic" in c_lower:
                if dark_pixel_ratio > 0.10 and laplacian_var > 120:
                    scores[c] += 3.3
            elif "dermatofibroma" in c_lower:
                if 80 < mean_luminance < 150 and laplacian_var > 100:
                    scores[c] += 3.2
            elif "contact" in c_lower:
                if erythema_ratio > 1.15:
                    scores[c] += 3.1

        score_arr = np.array([scores[c] for c in class_names], dtype=np.float32)
        score_arr = score_arr / np.sum(score_arr)
        return score_arr

    except Exception:
        import numpy as np  # type: ignore
        return np.ones(len(class_names), dtype=np.float32) / len(class_names)


def predict_pil_images(pil_images, raw_filename=None):
    """
    Inference entrypoint utilizing Machine Learning Engine (Google Gemini Vision AI / MobileNetV2 Deep Learning).
    """
    engine = get_ml_engine()
    primary_class, primary_confidence, differential_diagnoses, engine_source = engine.predict_images(pil_images, filename=raw_filename)
    dermatological_metrics = engine.extract_dermatological_features(pil_images[0])

    return primary_class, primary_confidence, differential_diagnoses, engine_source, dermatological_metrics




def predict_image(image_path):
    try:
        from PIL import Image, ImageOps  # type: ignore
        image = Image.open(image_path)
        try:
            image = ImageOps.exif_transpose(image)
        except Exception:
            pass

        if image.mode != "RGB":
            image = image.convert("RGB")

        raw_filename = os.path.basename(image_path)
        return predict_pil_images([image], raw_filename=raw_filename)
    except Exception as err:
        raise RuntimeError(f"Failed to process image file: {str(err)}")



# --------------------------------------------------
# Home
# --------------------------------------------------

@app.route("/")
def index():
    return render_template(
        "index.html",
        logged_in="user_id" in session
    )


# --------------------------------------------------
# Register
# --------------------------------------------------

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        if not name or not email or not password:
            flash("All fields are required.")
            return render_template("register.html")

        hashed_password = generate_password_hash(password)
        connection = get_db()

        try:
            connection.execute(
                """
                INSERT INTO users (name, email, password)
                VALUES (?, ?, ?)
                """,
                (name, email, hashed_password)
            )
            connection.commit()
            flash("Registration successful. Please login.")
            return redirect(url_for("login"))

        except sqlite3.IntegrityError:
            flash("Email already registered.")
        finally:
            connection.close()

    return render_template("register.html")


# --------------------------------------------------
# Login
# --------------------------------------------------

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        connection = get_db()
        user = connection.execute(
            "SELECT * FROM users WHERE email = ?",
            (email,)
        ).fetchone()
        connection.close()

        if user and check_password_hash(user["password"], password):
            guest_preds = session.get("guest_predictions", [])
            if guest_preds:
                conn_claim = get_db()
                try:
                    placeholders = ",".join("?" for _ in guest_preds)
                    conn_claim.execute(
                        f"UPDATE predictions SET user_id = ? WHERE id IN ({placeholders}) AND user_id IS NULL",
                        (user["id"], *guest_preds)
                    )
                    conn_claim.commit()
                finally:
                    conn_claim.close()
                session.pop("guest_predictions", None)
            session["user_id"] = user["id"]
            session["user_name"] = user["name"]
            return redirect(url_for("index"))

        flash("Invalid email or password.")

    return render_template("login.html")


# --------------------------------------------------
# Logout
# --------------------------------------------------

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("index"))


# --------------------------------------------------
# Forgot & Reset Password
# --------------------------------------------------

def _send_reset_email(to_email, reset_url):
    """Sends a password reset email if SMTP settings are configured; returns True if sent."""
    smtp_host = os.environ.get("SMTP_HOST", "").strip()
    smtp_user = os.environ.get("SMTP_USER", "").strip()
    smtp_pass = os.environ.get("SMTP_PASS", "").strip()
    if not (smtp_host and smtp_user and smtp_pass):
        return False

    try:
        import smtplib
        from email.message import EmailMessage

        smtp_port = int(os.environ.get("SMTP_PORT", 587))
        msg = EmailMessage()
        msg["Subject"] = "AI Skin Detection - Password Reset"
        msg["From"] = os.environ.get("SMTP_FROM", smtp_user)
        msg["To"] = to_email
        msg.set_content(
            f"Click the link below to reset your password (valid for 15 minutes):\n\n{reset_url}\n\n"
            "If you did not request this, you can safely ignore this email."
        )
        with smtplib.SMTP(smtp_host, smtp_port, timeout=10) as server:
            server.starttls()
            server.login(smtp_user, smtp_pass)
            server.send_message(msg)
        return True
    except Exception:
        return False


@app.route("/forgot-password", methods=["GET", "POST"])
def forgot_password():
    if request.method == "POST":
        import hashlib
        import time

        email = request.form.get("email", "").strip().lower()
        name = request.form.get("name", "").strip().lower()

        if not email or not name:
            flash("Please enter both your registered email and full name.")
            return render_template("forgot_password.html")

        connection = get_db()
        try:
            user = connection.execute(
                "SELECT id, name, email FROM users WHERE email = ?",
                (email,)
            ).fetchone()

            if not user or user["name"].strip().lower() != name:
                flash("Account details do not match. Please verify your registered email and full name.")
                return render_template("forgot_password.html")

            raw_token = secrets.token_urlsafe(32)
            token_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
            expires_at = int(time.time()) + 900  # 15 minutes

            connection.execute(
                "DELETE FROM password_resets WHERE user_id = ? OR expires_at < ?",
                (user["id"], int(time.time()))
            )
            connection.execute(
                "INSERT INTO password_resets (user_id, token_hash, expires_at, used) VALUES (?, ?, ?, 0)",
                (user["id"], token_hash, expires_at)
            )
            connection.commit()
        finally:
            connection.close()

        reset_url = url_for("reset_password", token=raw_token, _external=True)
        if _send_reset_email(user["email"], reset_url):
            flash("Password reset link has been sent to your registered email.")
            return redirect(url_for("login"))

        flash("Identity verified. Please set your new password below.")
        return redirect(url_for("reset_password", token=raw_token))

    return render_template("forgot_password.html")


@app.route("/reset-password/<token>", methods=["GET", "POST"])
def reset_password(token):
    import hashlib
    import time

    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    now_ts = int(time.time())

    connection = get_db()
    try:
        reset_row = connection.execute(
            """
            SELECT pr.id, pr.user_id, pr.expires_at, pr.used, u.email
            FROM password_resets pr
            JOIN users u ON u.id = pr.user_id
            WHERE pr.token_hash = ?
            """,
            (token_hash,)
        ).fetchone()

        if not reset_row or reset_row["used"] or reset_row["expires_at"] < now_ts:
            flash("This password reset link is invalid or has expired. Please request a new one.")
            return redirect(url_for("forgot_password"))

        if request.method == "POST":
            new_password = request.form.get("password", "")
            confirm_password = request.form.get("confirm_password", "")

            if len(new_password) < 6:
                flash("Password must be at least 6 characters long.")
                return render_template("reset_password.html", token=token, email=reset_row["email"])

            if new_password != confirm_password:
                flash("Passwords do not match.")
                return render_template("reset_password.html", token=token, email=reset_row["email"])

            hashed_pw = generate_password_hash(new_password)
            connection.execute(
                "UPDATE users SET password = ? WHERE id = ?",
                (hashed_pw, reset_row["user_id"])
            )
            connection.execute(
                "UPDATE password_resets SET used = 1 WHERE user_id = ?",
                (reset_row["user_id"],)
            )
            connection.commit()
            flash("Password updated successfully. Please login with your new password.")
            return redirect(url_for("login"))

        return render_template("reset_password.html", token=token, email=reset_row["email"])
    finally:
        connection.close()


# --------------------------------------------------
# Prediction
# --------------------------------------------------

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        flash("Please select or capture an image or video.")
        return redirect(url_for("index"))

    file = request.files["image"]

    if file.filename == "":
        flash("No file selected.")
        return redirect(url_for("index"))

    if not allowed_file(file.filename):
        flash("Allowed formats: JPG, JPEG, PNG, WEBP, BMP, HEIC, GIF, MP4, AVI, MOV, WEBM.")
        return redirect(url_for("index"))

    user_id = session.get("user_id")
    user_prefix = str(user_id) if user_id else "guest"

    ext = file.filename.rsplit(".", 1)[1].lower() if "." in file.filename else "jpg"
    base_part = secure_filename(file.filename.rsplit(".", 1)[0]) if "." in file.filename else secure_filename(file.filename)
    if not base_part:
        base_part = "lesion_scan"
    raw_filename = f"{base_part}.{ext}"
    quality_warning = None

    try:
        if is_video_file(raw_filename):
            video_filename = f"vid_{user_prefix}_{raw_filename}"
            video_path = os.path.join(app.config["UPLOAD_FOLDER"], video_filename)
            file.save(video_path)

            filename, _, pil_images = process_video_and_predict(
                video_path, app.config["UPLOAD_FOLDER"], user_prefix
            )
            disease, confidence, differential_diagnoses, engine_source, dermatological_metrics = predict_pil_images(
                pil_images, raw_filename=raw_filename
            )
        else:
            from PIL import Image, ImageOps  # type: ignore

            filename = f"{user_prefix}_{raw_filename}"
            file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(file_path)

            pil_img = Image.open(file_path)
            try:
                pil_img = ImageOps.exif_transpose(pil_img)
            except Exception:
                pass
            if pil_img.mode != "RGB":
                pil_img = pil_img.convert("RGB")

            quality_warning = check_image_quality_pil(pil_img)
            disease, confidence, differential_diagnoses, engine_source, dermatological_metrics = predict_pil_images(
                [pil_img], raw_filename=raw_filename
            )

        image_data_uri = None
        history_thumb_uri = None
        try:
            import base64 as _b64
            import io as _io
            from PIL import Image as _Img
            thumb_src = (pil_images[0] if is_video_file(raw_filename) else pil_img).convert("RGB")
            if IS_SERVERLESS:
                preview_img = thumb_src.copy()
                preview_img.thumbnail((720, 720), _Img.Resampling.BILINEAR)
                buf = _io.BytesIO()
                preview_img.save(buf, format="JPEG", quality=85)
                image_data_uri = "data:image/jpeg;base64," + _b64.b64encode(buf.getvalue()).decode("ascii")

            small_thumb = thumb_src.copy()
            small_thumb.thumbnail((160, 160), _Img.Resampling.BILINEAR)
            tbuf = _io.BytesIO()
            small_thumb.save(tbuf, format="JPEG", quality=72)
            history_thumb_uri = "data:image/jpeg;base64," + _b64.b64encode(tbuf.getvalue()).decode("ascii")
        except Exception:
            pass

        if differential_diagnoses and isinstance(differential_diagnoses[0].get("medical_info"), dict):
            medical_data = differential_diagnoses[0]["medical_info"]
        else:
            medical_data = get_medical_info(disease, exact_only=True)
        real_disease_name = medical_data.get("disease_name", disease)
        display_confidence = 100 if round(float(confidence), 2) >= 100.0 else round(float(confidence), 2)
        is_low_confidence = display_confidence < 40.0

        import json
        from datetime import datetime, timezone
        scan_uid = secrets.token_hex(12)
        created_at_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        icd10 = medical_data.get("icd10_code", "")
        category = medical_data.get("category", "")
        diff_json = json.dumps([{
            "class": d["class"],
            "confidence": d["confidence"],
            "icd10": d["medical_info"].get("icd10_code", "")
        } for d in differential_diagnoses])

        connection = get_db()
        cursor = connection.cursor()
        cursor.execute(
            """
            INSERT INTO predictions (user_id, image, prediction, confidence, icd10_code, category, differential_json, scan_uid, image_data, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                filename,
                real_disease_name,
                confidence,
                icd10,
                category,
                diff_json,
                scan_uid,
                history_thumb_uri,
                created_at_str
            )
        )
        prediction_id = cursor.lastrowid
        connection.commit()
        connection.close()


        if not user_id:
            guest_preds = session.get("guest_predictions", [])
            guest_preds.append(prediction_id)
            session["guest_predictions"] = guest_preds

        return render_template(
            "result.html",
            disease=real_disease_name,
            confidence=display_confidence,
            image=filename,
            image_data_uri=image_data_uri,
            history_thumb_uri=history_thumb_uri,
            scan_uid=scan_uid,
            prediction_id=prediction_id,
            created_at=created_at_str,
            history_scope=(f"user_{user_id}" if user_id else "guest"),
            medical_data=medical_data,
            differential_diagnoses=differential_diagnoses,
            engine_source=engine_source,
            dermatological_metrics=dermatological_metrics,
            is_low_confidence=is_low_confidence,
            quality_warning=quality_warning,
            is_guest=(user_id is None),
            logged_in=(user_id is not None)
        )

    except Exception as error:
        print("Prediction error:", error)
        flash(str(error) if isinstance(error, RuntimeError) else "Unable to process the uploaded file.")
        return redirect(url_for("index"))


# --------------------------------------------------
# Prediction history
# --------------------------------------------------

@app.route("/history")
def history():
    user_id = session.get("user_id")

    connection = get_db()
    if user_id:
        rows = connection.execute(
            """
            SELECT *
            FROM predictions
            WHERE user_id = ? OR user_id IS NULL
            ORDER BY created_at DESC, id DESC
            """,
            (user_id,)
        ).fetchall()
    else:
        rows = connection.execute(
            """
            SELECT *
            FROM predictions
            WHERE user_id IS NULL
            ORDER BY created_at DESC, id DESC
            """
        ).fetchall()
    connection.close()

    upload_folder = app.config["UPLOAD_FOLDER"]
    predictions = []
    for row in rows:
        item = dict(row)
        img_name = item.get("image") or ""
        has_disk_file = bool(img_name and os.path.exists(os.path.join(upload_folder, img_name)))
        has_inline_thumb = bool(item.get("image_data"))
        if not has_disk_file and not has_inline_thumb:
            continue

        item["has_disk_file"] = has_disk_file
        med_data = get_medical_info(item["prediction"], exact_only=True)
        if item.get("icd10_code") and "R21" in med_data.get("icd10_code", ""):
            med_data["icd10_code"] = item["icd10_code"]
        if item.get("category") and med_data.get("category") == "Dermatological Assessment":
            med_data["category"] = item["category"]

        conf_val = float(item.get("confidence") or 0.0)
        item["display_confidence"] = "100%" if round(conf_val, 2) >= 100.0 else f"{conf_val:.2f}%"
        item["medical_data"] = med_data
        predictions.append(item)

    return render_template(
        "history.html",
        predictions=predictions,
        history_scope=(f"user_{user_id}" if user_id else "guest"),
        is_guest=(user_id is None),
        logged_in=(user_id is not None)
    )


def _cleanup_unused_upload(connection, image_filename):
    """Deletes an uploaded scan image only if no other prediction row references it."""
    if not image_filename:
        return
    ref_count = connection.execute(
        "SELECT COUNT(*) FROM predictions WHERE image = ?",
        (image_filename,)
    ).fetchone()[0]
    if ref_count == 0:
        upload_root = os.path.abspath(app.config["UPLOAD_FOLDER"])
        target_path = os.path.abspath(os.path.join(upload_root, os.path.basename(image_filename)))
        if target_path.startswith(upload_root + os.sep) and os.path.exists(target_path):
            try:
                os.remove(target_path)
            except OSError:
                pass


@app.route("/history/delete/<int:prediction_id>", methods=["POST"])
def delete_history_item(prediction_id):
    user_id = session.get("user_id")
    guest_preds = session.get("guest_predictions", [])

    connection = get_db()
    try:
        if user_id:
            row = connection.execute(
                "SELECT id, image FROM predictions WHERE id = ? AND (user_id = ? OR user_id IS NULL)",
                (prediction_id, user_id)
            ).fetchone()
        else:
            row = connection.execute(
                "SELECT id, image FROM predictions WHERE id = ? AND user_id IS NULL",
                (prediction_id,)
            ).fetchone()

        if row is None:
            flash("History record not found or access denied.")
            return redirect(url_for("history"))

        image_filename = row["image"]
        connection.execute("DELETE FROM predictions WHERE id = ?", (prediction_id,))
        connection.commit()
        _cleanup_unused_upload(connection, image_filename)

        if prediction_id in guest_preds:
            session["guest_predictions"] = [pid for pid in guest_preds if pid != prediction_id]

        flash("Analysis history record deleted.")
    finally:
        connection.close()

    return redirect(url_for("history"))


@app.route("/history/delete-uid/<scan_uid>", methods=["POST"])
def delete_history_by_uid(scan_uid):
    """Deletes a prediction record by globally unique scan_uid (safe across serverless containers)."""
    user_id = session.get("user_id")
    guest_preds = session.get("guest_predictions", [])

    connection = get_db()
    try:
        if user_id:
            row = connection.execute(
                "SELECT id, image FROM predictions WHERE scan_uid = ? AND (user_id = ? OR user_id IS NULL)",
                (scan_uid, user_id)
            ).fetchone()
        else:
            row = connection.execute(
                "SELECT id, image FROM predictions WHERE scan_uid = ? AND user_id IS NULL",
                (scan_uid,)
            ).fetchone()

        if row is not None:
            pid = row["id"]
            image_filename = row["image"]
            connection.execute("DELETE FROM predictions WHERE id = ?", (pid,))
            connection.commit()
            _cleanup_unused_upload(connection, image_filename)
            if pid in guest_preds:
                session["guest_predictions"] = [x for x in guest_preds if x != pid]
        return jsonify({"success": True})
    finally:
        connection.close()


@app.route("/history/clear", methods=["POST"])
def clear_history():
    user_id = session.get("user_id")

    connection = get_db()
    try:
        if user_id:
            rows = connection.execute(
                "SELECT image FROM predictions WHERE user_id = ? OR user_id IS NULL",
                (user_id,)
            ).fetchall()
            connection.execute("DELETE FROM predictions WHERE user_id = ? OR user_id IS NULL", (user_id,))
        else:
            rows = connection.execute(
                "SELECT image FROM predictions WHERE user_id IS NULL"
            ).fetchall()
            connection.execute("DELETE FROM predictions WHERE user_id IS NULL")

        session["guest_predictions"] = []
        connection.commit()
        for img_name in {r["image"] for r in rows if r["image"]}:
            _cleanup_unused_upload(connection, img_name)

        if rows:
            flash("All analysis history cleared.")
    finally:
        connection.close()

    return redirect(url_for("history"))


# --------------------------------------------------
# Medicine Voice & Text Search Page
# --------------------------------------------------

@app.route("/medicine-search")
def medicine_search():
    return render_template(
        "medicine_search.html",
        logged_in="user_id" in session
    )


# --------------------------------------------------
# Medicine Info JSON API Endpoint
# --------------------------------------------------

@app.route("/api/medicine-info")
def api_medicine_info():
    query = request.args.get("q", "").strip()
    if not query:
        return jsonify({"error": "No query provided"}), 400

    info = get_ml_engine().resolve_medical_info_for_query(query)
    return jsonify({
        "query": query,
        "result": info
    })


# --------------------------------------------------
# Google-like Autocomplete Suggestion API Endpoint
# --------------------------------------------------

@app.route("/api/suggest-disease")
def api_suggest_disease():
    query = request.args.get("q", "").strip()
    suggestions = get_autocomplete_suggestions(query, limit=6)
    return jsonify({
        "query": query,
        "suggestions": suggestions
    })


# --------------------------------------------------
# Google-like Disease Spell Corrector API Endpoint
# --------------------------------------------------

@app.route("/api/correct-disease-name")
def api_correct_disease_name():
    query = request.args.get("q", "").strip()
    if not query:
        return jsonify({"error": "No query provided"}), 400
    res = correct_disease_name(query)
    return jsonify({
        "query": query,
        "result": res
    })



# --------------------------------------------------
# Google Gemini Vision AI Key API Endpoints
# --------------------------------------------------

@app.route("/api/set-gemini-key", methods=["POST"])
def api_set_gemini_key():
    data = request.get_json() or {}
    key = data.get("api_key", "").strip()
    if not key:
        return jsonify({"error": "No API key provided"}), 400

    session["gemini_api_key"] = key
    os.environ["GEMINI_API_KEY"] = key
    key_file = os.path.join(RUNTIME_DIR, ".gemini_key") if IS_SERVERLESS else os.path.join(BASE_DIR, ".gemini_key")
    try:
        with open(key_file, "w", encoding="utf-8") as f:
            f.write(key)
    except Exception:
        pass
    get_ml_engine().reset_api_state()
    return jsonify({
        "success": True,
        "message": "Google Gemini Vision AI enabled! Accurate Google AI disease detection activated."
    })


@app.route("/api/get-gemini-status")
def api_get_gemini_status():
    engine = get_ml_engine()
    key = engine.get_api_key()
    has_key = key is not None and len(key) > 10
    return jsonify({
        "has_key": has_key,
        "masked_key": f"{key[:6]}...{key[-4:]}" if has_key and key else None
    })


# --------------------------------------------------
# Run application
# --------------------------------------------------

if __name__ == "__main__":
    host = os.environ.get("FLASK_RUN_HOST", "127.0.0.1")
    port = int(os.environ.get("FLASK_RUN_PORT", 5000))
    app.run(
        debug=True,
        host=host,
        port=port
    )

