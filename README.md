# 👷 Smart Labour Monitoring System

A real-time worker activity classification system that uses an **MPU6050 accelerometer sensor** connected to an **Arduino** and a **1D Convolutional Neural Network (CNN)** to predict whether a labourer is **Working** or **Not Working**.

Built as a capstone project to demonstrate IoT-based activity recognition with deep learning.

---

## 📋 Table of Contents

- [Features](#-features)
- [System Architecture](#-system-architecture)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Usage](#-usage)
- [Model Details](#-model-details)
- [API Endpoints](#-api-endpoints)
- [Configuration](#-configuration)

---

## ✨ Features

- **Real-time Monitoring** — Live accelerometer data streaming from MPU6050 via Arduino serial connection
- **Deep Learning Classification** — 1D CNN model classifies activities as "Working" or "Not Working"
- **Signal Processing Pipeline** — Baseline correction → dead-zone filtering → moving-average smoothing
- **Auto-Calibration** — Automatically calibrates sensor baseline on startup
- **Motion Check (magnitude)** — Computes |A| = √(x² + y² + z²) per reading; if it barely varies over the 50-sample window (a resting worker), the result is "Not Working" before the model runs
- **Manual Prediction** — Enter acceleration values manually to test the model
- **Live Web Dashboard** — Beautiful, responsive UI with real-time sensor values, connection status, and predictions
- **Debug Mode** — Built-in debug panel for diagnostics

---

## 🏗 System Architecture

```
┌──────────────┐    Serial    ┌────────────────┐    HTTP     ┌──────────────┐
│  MPU6050     │───────────►  │  Flask Server  │ ◄────────►  │  Web Browser │
│  + Arduino   │   (COM Port) │  (Python)      │  (API)      │  (Dashboard) │
└──────────────┘              └────────────────┘              └──────────────┘
                                     │
                              ┌──────┴──────┐
                              │             │
                         ┌────▼────┐  ┌─────▼─────┐
                         │ sensor  │  │   model   │
                         │  .py    │  │   .py     │
                         │         │  │           │
                         │ Signal  │  │ Keras CNN │
                         │ Process │  │ Predict   │
                         └─────────┘  └───────────┘
```

---

## 🛠 Tech Stack

| Component | Technology |
|-----------|-----------|
| **Sensor** | MPU6050 (6-axis accelerometer + gyroscope) |
| **Microcontroller** | Arduino |
| **Backend** | Python, Flask |
| **Deep Learning** | TensorFlow / Keras (1D CNN) |
| **Data Processing** | NumPy, Pandas, Scikit-learn |
| **Serial Communication** | PySerial |
| **Frontend** | HTML5, CSS3, JavaScript |

---

## 📁 Project Structure

```
Smart-Labour-Monitoring-System/
├── app.py                  # Flask web server with API endpoints
├── model.py                # Model loading and prediction logic
├── sensor.py               # Serial sensor reader with signal processing
├── train.py                # Training script for the CNN model
├── model.keras             # Pre-trained Keras CNN model
├── scaler.pkl              # Fitted StandardScaler for feature normalization
├── requirements.txt        # Python dependencies
├── SMARTLABOURMONITORINGSYSTEM.ipynb  # Jupyter notebook (exploration/training)
├── templates/
│   └── index.html          # Web dashboard (Jinja2 template)
├── static/
│   └── style.css           # Dashboard styles
└── .gitignore
```

---

## 🚀 Installation

### Prerequisites

- Python 3.12 (versions in `requirements.txt` are pinned and tested with it)
- Arduino Uno with MPU6050 sensor (for live monitoring)

> **Windows:** TensorFlow has very long file paths. If `pip install` fails with
> `No such file or directory ... .upb.h`, either enable
> [long path support](https://learn.microsoft.com/windows/win32/fileio/maximum-file-path-limitation)
> or create the virtual environment in a short folder, e.g. `python -m venv C:\venvs\slm`.

### Steps

1. **Clone the repository**
   ```bash
   git clone https://github.com/Drax440/Smart-Labour-Monitoring-System-.git
   cd Smart-Labour-Monitoring-System-
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate        # Linux/Mac
   venv\Scripts\activate           # Windows
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the application**
   ```bash
   python app.py
   ```

5. **Open in browser**
   ```
   http://localhost:5000
   ```

---

## 💡 Usage

### Live Monitoring (with Arduino + MPU6050)

1. Wire the MPU6050 to the Arduino Uno (VCC→5V, GND→GND, SDA→A4, SCL→A5) and upload
   `arduino/mpu6050_stream/mpu6050_stream.ino` with the Arduino IDE.
   If the Serial Monitor reports the sensor is not found, upload `arduino/i2c_scanner/i2c_scanner.ino`
   to check the wiring. **Close the Serial Monitor afterwards**: only one program can use the COM port.
2. Connect the Arduino to your computer via USB
3. Start the application: `python app.py`
4. Open `http://localhost:5000` in your browser
5. Click **"Start Live"** to begin real-time monitoring
6. Keep the sensor still while it auto-calibrates (~2 s), then it starts predicting activity

### Manual Prediction (without hardware)

1. Start the application: `python app.py`
2. Open `http://localhost:5000`
3. Scroll to the **Manual Input** section
4. Enter X, Y, Z acceleration values
5. Click **"Predict Activity"** to get the classification result

---

## 🧠 Model Details

| Parameter | Value |
|-----------|-------|
| **Architecture** | 1D CNN (Conv1D) |
| **Input Shape** | (50, 3) — 50 time-steps × 3 axes |
| **Layers** | Conv1D(64) → MaxPool → Conv1D(128) → MaxPool → Flatten → Dense(64) → Dropout(0.5) → Dense(1, sigmoid) |
| **Optimizer** | Adam (lr=0.001) |
| **Loss** | Binary Crossentropy |
| **Output** | Binary — "Working" (>0.5) / "Not Working" (≤0.5) |

### Training Activities

| Working (Label = 1) | Not Working (Label = 0) |
|---------------------|------------------------|
| Painting | Sitting |
| Sawing | Standing |
| Screwing | |
| Lifting Load | |
| Masonry | |
| Hammering | |

### Retraining the Model

Put the 8 `*_fixed_augmented.csv` files in a `data/` folder next to `train.py` (or pass a folder), then:

```bash
python train.py                 # uses ./data
python train.py C:\path\to\csvs
```

This windows each file separately, splits each file chronologically (first 80% train, last 20% test, with no
overlapping samples), trains the CNN, and saves `model.keras` + `scaler.pkl`. Test accuracy from this split is
lower than with a random split of overlapping windows, but it is an honest estimate.

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Web dashboard |
| `POST` | `/predict` | Manual prediction (form data: xacc, yacc, zacc) |
| `GET` | `/live-data` | JSON: live sensor values + model prediction |
| `GET` | `/sensor-status` | JSON: sensor connection status |
| `POST` | `/recalibrate` | Trigger sensor re-calibration (requires header `X-Requested-With: fetch`) |
| `GET` | `/debug` | JSON: full debug information |

---

## ⚙️ Configuration

Environment variables for customization:

| Variable | Default | Description |
|----------|---------|-------------|
| `SENSOR_PORT` | `COM3` | Arduino serial port |
| `SENSOR_BAUD` | `9600` | Serial baud rate |
| `APP_DEBUG` | `0` | Enable Flask debug mode with the interactive debugger (`1` to enable). Local use only: never combine with a non-local `APP_HOST` |
| `APP_HOST` | `127.0.0.1` | Address the server binds to. Set `0.0.0.0` to allow access from other devices on the network |
| `SENSOR_DEBUG` | `0` | Print sensor pipeline values (`1` to enable) |
| `MODEL_DEBUG` | `0` | Print model prediction internals (`1` to enable) |
| `MODEL_UNIT_SCALE` | `9.80665` | Training-data units per 1 g. Live readings are converted to these units before the model (`9.80665` = m/s²; use `1` if the training CSVs are in g) |
| `MOTION_THRESHOLD` | `0.05` | Motion level in g below which activity is "Not Working". Live: std-dev of \|A\| over the window. Manual: \|A\| of the entered values |

---

## 📄 License

This project is developed as a Capstone Project.

---

<p align="center">Made with ❤️ as a Capstone Project</p>
