import os
import sys
import warnings
import logging
import importlib.util
import subprocess

# Suppress noisy C++ TensorFlow logs and warnings in terminal
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
warnings.filterwarnings("ignore")
logging.getLogger("tensorflow").setLevel(logging.ERROR)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INNER_DIR = os.path.join(BASE_DIR, "skin_disease_detection")

# Auto-detect virtual environment python if global system python is executed
VENV_PYTHON = os.path.join(BASE_DIR, "venv", "Scripts", "python.exe")
if os.path.exists(VENV_PYTHON) and os.path.abspath(sys.executable).lower() != os.path.abspath(VENV_PYTHON).lower():
    print("Redirecting execution to project virtual environment (venv)...")
    cmd = [VENV_PYTHON] + sys.argv
    res = subprocess.run(cmd)
    sys.exit(res.returncode)

for d in [BASE_DIR, INNER_DIR]:
    if d not in sys.path:
        sys.path.insert(0, d)

try:
    from skin_disease_detection.app import app  # type: ignore
except (ImportError, ModuleNotFoundError):
    try:
        from app import app  # type: ignore
    except (ImportError, ModuleNotFoundError):
        app = None  # type: ignore

if __name__ == "__main__":
    host = os.environ.get("FLASK_RUN_HOST", "127.0.0.1")
    port = int(os.environ.get("FLASK_RUN_PORT", 5000))
    print(f"Starting AI Skin Disease Detection Server on http://{host}:{port}...")
    if app:
        app.run(
            debug=True,
            host=host,
            port=port
        )


