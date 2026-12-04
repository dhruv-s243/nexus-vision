# Nexus Vision

**Nexus Vision** is a real-time face-recognition attendance and monitoring system built with **Python (Flask + Flask-SocketIO)**, **OpenCV / InsightFace**, **MongoDB**, and a dark glassmorphism **Bootstrap 5 + Vanilla ES Modules** web interface.

---

## Features

- **Real-Time Face Recognition & Streaming**: Multi-threaded per-camera capture supporting both **local System / USB Webcams** (with device auto-discovery) and **RTSP / IP Camera streams**, rendered live via MJPEG with bounding-box overlays.
- **Live Dashboard**: Real-time detection feed and daily metrics (enrolled persons, cameras, detections, unique known/unknown visitors) pushed over **Socket.IO**.
- **Multi-Angle Enrollment Wizard**: Enroll personnel using browser webcam capture, live backend camera frame snapshots (**Live Preview + Snap Frame**), or image file uploads.
- **Unrecognized Visitor Queue**: De-duplicates unknown faces by embedding similarity, tracks `seen_count`, and promotes visitors into Recognized Persons in one click.
- **Automated Attendance & Reporting**: Calculates `first_entry`, `last_exit`, and paired `entry -> exit` working hours using MongoDB aggregation pipelines, with pagination, per-person log drawers, and **CSV / Excel (`.xlsx`)** export.
- **Analytics & Audit Logs**: Interactive **Chart.js** trends (7/30/90 days, peak hours, known vs. unknown share) and searchable per-employee detection logs with snapshot previews.
- **Single-Service Launcher**: Run database initialization, backend API, WebSockets, video streaming, and static frontend from a single command (`python run.py`).

---

## Tech Stack

- **Backend**: Python 3.11+, Flask, Flask-SocketIO, Flask-CORS, PyMongo, Werkzeug, python-dotenv
- **Computer Vision**: OpenCV, InsightFace (512-d ArcFace embeddings + ONNXRuntime), vectorized NumPy cosine similarity matching
- **Database**: MongoDB (`users`, `cameras`, `recognized_persons`, `unrecognized_persons`, `detection_logs`)
- **Frontend**: Pure static multi-page HTML, Bootstrap 5, Font Awesome 6, Socket.IO client, Chart.js, Vanilla ES Modules

---

## Project Structure

```text
own_face/
├── run.py                          # Root launcher (delegates to nexus-vision/run.py)
├── .gitignore
├── README.md
└── nexus-vision/
    ├── run.py                      # Unified single-service runner (DB init + API + UI)
    ├── .env.example                # Environment configuration template
    ├── backend/
    │   ├── app.py                  # Flask REST API, MJPEG streams, Socket.IO events
    │   ├── database_manager.py     # MongoDB access, indexes, aggregation pipelines
    │   ├── face_engine.py          # Detection, embedding extraction, NumPy matcher
    │   ├── camera_manager.py       # Per-camera worker threads & live MJPEG streams
    │   ├── requirements.txt
    │   ├── scripts/
    │   │   ├── init_db.py          # Create collections/indexes & seed admin user
    │   │   ├── manage_users.py     # Interactive CLI: add user
    │   │   └── reset_password.py   # Interactive CLI: reset password
    │   └── tests/
    │       ├── test_api.py
    │       └── test_attendance_and_matching.py
    └── frontend/
        ├── package.json
        ├── vite.config.js
        ├── public/                 # Local Bootstrap 5, Font Awesome 6, Chart.js, Socket.IO, theme.css
        ├── src/                    # api.js, layout.js
        └── *.html                  # login, signup, index, cameras, training, attendance, reports, analytics, user_logs
```

---

## Quick Start

### 1. Prerequisites
- **Python 3.11+**
- **MongoDB** running locally (`mongodb://127.0.0.1:27017/`) or a MongoDB Atlas URI

### 2. Create Virtual Environment & Install Dependencies
```powershell
python -m venv venv
venv\Scripts\activate
pip install -r nexus-vision\backend\requirements.txt
```

### 3. Configure Environment Variables
Copy the template and update `SECRET_KEY`, `MONGO_URI`, `ADMIN_USERNAME`, and `ADMIN_PASSWORD`:

```powershell
copy nexus-vision\.env.example nexus-vision\.env
```

Generate a strong `SECRET_KEY`:
```powershell
python -c "import secrets; print(secrets.token_hex(32))"
```

### 4. Run the Full Project (Single Service)
```powershell
python run.py
```
Open **`http://127.0.0.1:5000/login.html`** in your browser and sign in with the `ADMIN_USERNAME` and `ADMIN_PASSWORD` configured in `nexus-vision/.env`.

*(Note: Use `http://127.0.0.1:5000` or `http://localhost:5000` if using browser webcam capture, or use the built-in **Live Preview + Snap Frame** option from any configured camera.)*

---

## Optional Commands

- **Run with Vite HMR dev server (`:5173`)**:
  ```powershell
  python nexus-vision\run.py --with-vite
  ```
- **Manage operator accounts via CLI**:
  ```powershell
  python nexus-vision\backend\scripts\manage_users.py
  python nexus-vision\backend\scripts\reset_password.py
  ```
- **Run unit & integration tests**:
  ```powershell
  cd nexus-vision
  pytest backend\tests -v
  ```
