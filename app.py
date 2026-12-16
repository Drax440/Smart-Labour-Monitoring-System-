"""
app.py — Flask web application for Labour Activity Monitoring.

Routes:
    GET  /              → Renders the homepage with input form + live monitor
    POST /predict       → Accepts accelerometer values (manual), returns prediction
    GET  /live-data     → JSON: live sensor values + model prediction
    GET  /sensor-status → JSON: serial connection status
    POST /recalibrate   → Triggers sensor re-calibration
    GET  /debug         → JSON: full debug information

Configuration (environment variables):
    SENSOR_PORT   — Arduino serial port (default: COM3)
    SENSOR_BAUD   — Serial baud rate (default: 9600)
    APP_DEBUG     — "1" to enable Flask debug mode (interactive debugger; local use only)
    APP_HOST      — Address to bind (default: 127.0.0.1; use 0.0.0.0 for LAN access)
    SENSOR_DEBUG  — "1" to print sensor pipeline values
    MODEL_DEBUG   — "1" to print model prediction internals
    MOTION_THRESHOLD — motion level (g) below which activity is "Not Working" (default: 0.05)

Usage:
    python app.py
"""

import math
import os
from flask import Flask, render_template, request, jsonify, abort

# ============================
# Create Flask app
# ============================
app = Flask(__name__)

APP_DEBUG = os.environ.get("APP_DEBUG", "0") == "1"
APP_HOST = os.environ.get("APP_HOST", "127.0.0.1")

# A live prediction is only shown while readings keep arriving.
STALE_AFTER_SECONDS = 2.0

_LOOPBACK_NAMES = {"127.0.0.1", "localhost", "::1"}


@app.before_request
def _reject_foreign_host():
    """
    When serving on localhost only, refuse requests whose Host header is not a
    local name. Blocks DNS-rebinding attacks, where a malicious website points
    its own domain at 127.0.0.1 to read this app's API from the browser.
    """
    if APP_HOST not in _LOOPBACK_NAMES:
        return None
    host = request.host or ""
    name = host[1:].split("]")[0] if host.startswith("[") else host.split(":")[0]
    if name not in _LOOPBACK_NAMES:
        abort(403)
    return None

# ============================
# Start the background sensor reader on app startup
# ============================
SENSOR_PORT = os.environ.get("SENSOR_PORT", "COM3")
SENSOR_BAUD = int(os.environ.get("SENSOR_BAUD", "9600"))

from sensor import start_sensor  # noqa: E402
start_sensor(port=SENSOR_PORT, baud=SENSOR_BAUD)

from model import MOTION_THRESHOLD  # noqa: E402


# ============================
# Routes
# ============================
@app.route("/")
def home():
    """Render the homepage with the prediction form and live monitor."""
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """
    Handle manual prediction requests.
    Reads xacc, yacc, zacc from the form, calls the model,
    and returns the result to the same page.
    """
    try:
        # --- Validate and parse form inputs ---
        xacc_str = request.form.get("xacc", "").strip()
        yacc_str = request.form.get("yacc", "").strip()
        zacc_str = request.form.get("zacc", "").strip()

        if not xacc_str or not yacc_str or not zacc_str:
            return render_template(
                "index.html",
                error="All three fields (X, Y, Z acceleration) are required.",
            )

        try:
            xacc = float(xacc_str)
            yacc = float(yacc_str)
            zacc = float(zacc_str)
        except ValueError:
            return render_template(
                "index.html",
                error="Please enter valid numeric values for all acceleration fields.",
            )

        if not all(math.isfinite(v) for v in (xacc, yacc, zacc)):
            return render_template(
                "index.html",
                error="Acceleration values must be finite numbers (not nan or inf).",
            )

        # --- Run prediction ---
        from model import predict_single

        result = predict_single(xacc, yacc, zacc)

        return render_template(
            "index.html",
            prediction=result["label"],
            magnitude=result["magnitude"],
            decided_by=result["decided_by"],
            xacc=xacc_str,
            yacc=yacc_str,
            zacc=zacc_str,
        )

    except FileNotFoundError as e:
        return render_template(
            "index.html",
            error=f"Model not found: {e}. Please run 'python train.py' first.",
        )
    except RuntimeError as e:
        return render_template(
            "index.html",
            error=f"Model error: {e}",
        )
    except Exception:
        app.logger.exception("Unexpected error in /predict")
        return render_template(
            "index.html",
            error="An unexpected error occurred. See the server log for details.",
        )


# ============================
# Live data API endpoints
# ============================
@app.route("/live-data")
def live_data():
    """
    JSON endpoint: returns current sensor values + model prediction.
    Called by the frontend JavaScript every ~1 second.

    Response format:
    {
        "connected": true/false,
        "calibrated": true/false,
        "buffer_ready": true/false,
        "buffer_count": 0-50,
        "sensor_values": [ax, ay, az] or null,
        "sensor_values_raw": [ax, ay, az] or null,
        "gyro_values": [gx, gy, gz] or null,
        "baseline": [ax, ay, az],
        "magnitude": |a| of latest reading in g (~1.0 at rest) or null,
        "motion": std-dev of |a| over the window in g or null,
        "motion_threshold": float,
        "decided_by": "motion" / "model" / null,
        "prediction": "Working" / "Not Working" / null,
        "data_age": seconds since the last sensor reading or null,
        "error": "" or error message,
        "timestamp": ISO timestamp
    }
    """
    from sensor import get_sensor_data
    from datetime import datetime

    sensor = get_sensor_data()

    response = {
        "connected": sensor["connected"],
        "calibrated": sensor.get("calibrated", False),
        "buffer_ready": sensor["buffer_ready"],
        "buffer_count": sensor["buffer_count"],
        "sensor_values": sensor["latest"],
        "sensor_values_raw": sensor.get("latest_raw"),
        "gyro_values": sensor.get("latest_gyro"),
        "baseline": sensor.get("baseline", [0, 0, 0]),
        "magnitude": sensor.get("magnitude"),
        "motion": sensor.get("motion"),
        "motion_threshold": MOTION_THRESHOLD,
        "decided_by": None,
        "prediction": None,
        "data_age": sensor.get("data_age"),
        "error": sensor["error"],
        "timestamp": datetime.now().isoformat(),
    }

    # Readings stopped (loose wire, sensor not found, ...): don't keep showing
    # the last prediction as if it were current.
    age = sensor.get("data_age")
    stale = sensor["connected"] and (age is None or age > STALE_AFTER_SECONDS)
    if stale and not response["error"]:
        device_msg = sensor.get("device_message")
        if age is None:
            response["error"] = "Waiting for readings from the Arduino…"
        else:
            response["error"] = f"No sensor readings for {age:.0f} s — check the MPU6050 wiring."
        if device_msg:
            response["error"] += f" Arduino says: {device_msg}"

    # Run prediction only when the buffer has 50 fresh processed samples
    if sensor["buffer_ready"] and not stale:
        try:
            from model import predict_live

            result = predict_live(sensor["window"], sensor.get("motion"), sensor.get("g_unit", 1.0))
            response["prediction"] = result["label"]
            response["decided_by"] = result["decided_by"]
        except Exception:
            app.logger.exception("Live prediction failed")
            response["error"] = "Prediction error. See the server log for details."

    return jsonify(response)


@app.route("/sensor-status")
def sensor_status():
    """JSON endpoint: quick status check (no prediction)."""
    from sensor import get_sensor_data

    sensor = get_sensor_data()
    return jsonify({
        "connected": sensor["connected"],
        "calibrated": sensor.get("calibrated", False),
        "buffer_count": sensor["buffer_count"],
        "buffer_ready": sensor["buffer_ready"],
        "error": sensor["error"],
    })


@app.route("/recalibrate", methods=["POST"])
def recalibrate():
    """
    Trigger a sensor re-calibration.
    Clears the baseline and buffer so a fresh offset is computed.
    """
    # Cross-site HTML forms cannot set custom headers, and browsers block
    # cross-origin fetch() with them (no CORS here), so this stops other
    # websites from triggering a recalibration (CSRF).
    if request.headers.get("X-Requested-With") != "fetch":
        abort(403)

    from sensor import calibrate_sensor

    calibrate_sensor()
    return jsonify({"status": "ok", "message": "Re-calibration started"})


@app.route("/debug")
def debug_info():
    """
    JSON endpoint: full debug information for diagnostics.
    Returns sensor state, model status, and configuration.
    """
    from sensor import get_sensor_data
    from model import get_model_status

    sensor = get_sensor_data()
    model_status = get_model_status()

    return jsonify({
        "sensor": {
            "connected": sensor["connected"],
            "calibrated": sensor.get("calibrated", False),
            "buffer_count": sensor["buffer_count"],
            "buffer_ready": sensor["buffer_ready"],
            "baseline": sensor.get("baseline", [0, 0, 0]),
            "latest_raw": sensor.get("latest_raw"),
            "latest_processed": sensor.get("latest"),
            "latest_gyro": sensor.get("latest_gyro"),
            "magnitude": sensor.get("magnitude"),
            "motion": sensor.get("motion"),
            "g_unit": sensor.get("g_unit"),
            "data_age": sensor.get("data_age"),
            "device_message": sensor.get("device_message"),
            "error": sensor["error"],
        },
        "model": model_status,
        "config": {
            "sensor_port": SENSOR_PORT,
            "sensor_baud": SENSOR_BAUD,
            "app_debug": APP_DEBUG,
            "motion_threshold": MOTION_THRESHOLD,
        },
    })


# ============================
# Entry point
# ============================
if __name__ == "__main__":
    # Debug mode (interactive Werkzeug debugger = code execution) is opt-in via
    # APP_DEBUG=1, and the server binds to localhost unless APP_HOST is set.
    # Never combine APP_DEBUG=1 with a non-local APP_HOST.
    # use_reloader=False prevents the sensor thread from being started twice
    app.run(
        debug=APP_DEBUG,
        host=APP_HOST,
        port=5000,
        use_reloader=False,
    )
