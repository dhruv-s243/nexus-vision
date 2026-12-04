# Nexus Vision

Real-time face-recognition attendance and monitoring system built with **Flask**, **Flask-SocketIO**, **OpenCV / InsightFace**, **MongoDB**, and a static **Bootstrap 5 + Vanilla ES Modules** dark glassmorphism frontend.

---

## Architecture Overview

- **Backend (`backend/`)**: Python 3.11+ Flask + Flask-SocketIO (`threading` mode) REST API, per-camera worker threads with MJPEG live streaming, InsightFace (512-d ArcFace) embedding engine with vectorized NumPy cosine matching, and `DatabaseManager` encapsulating all MongoDB collections, indexes, and aggregation pipelines.
- **Database**: MongoDB (`users`, `cameras`, `recognized_persons`, `unrecognized_persons`, `detection_logs`).
- **Frontend (`frontend/`)**: Pure static HTML pages with local vendor copies (Bootstrap 5, Font Awesome 6, Socket.IO client, Chart.js) and vanilla ES modules (`src/api.js`, `src/layout.js`). Served via Vite (`npm run dev`) or any static server.

---

## Project Structure

```text
nexus-vision/
├── backend/
│   ├── app.py                  # Flask app, REST API routes, Socket.IO events
│   ├── database_manager.py     # All MongoDB access (class DatabaseManager)
│   ├── face_engine.py          # Detection, embedding extraction, NumPy cosine matching
│   ├── camera_manager.py       # Per-camera worker threads & MJPEG streaming
│   ├── scripts/
│   │   ├── init_db.py          # Create collections, indexes, seed admin user
│   │   ├── manage_users.py     # CLI: add user interactively
│   │   └── reset_password.py   # CLI: reset a user's password
│   ├── tests/
│   │   ├── test_attendance_and_matching.py
│   │   └── test_api.py
│   └── requirements.txt
├── frontend/
│   ├── public/
│   │   ├── vendor/             # Local Bootstrap 5, Font Awesome 6, Socket.IO, Chart.js
│   │   ├── css/theme.css       # Dark glassmorphism theme
│   │   ├── images/default_avatar.png
│   │   └── main.js
│   ├── src/
│   │   ├── api.js
│   │   └── layout.js
│   ├── package.json
│   ├── vite.config.js
│   └── *.html                  # Static multi-page app + _modals.html
├── .env.example
└── README.md
```

---

## Setup Instructions

### 1. Install MongoDB
- Install MongoDB Community Server locally (listening on `mongodb://127.0.0.1:27017/`) or provision a MongoDB Atlas cluster.

### 2. Configure Environment Variables
Copy `.env.example` to `.env` in the `nexus-vision/` root and update all secrets:

```bash
cp .env.example .env
```

Generate a strong `SECRET_KEY`:

```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

Set `ADMIN_USERNAME` and `ADMIN_PASSWORD` in `.env` before running `init_db.py`.

### 3. Install Backend Dependencies
Create and activate a virtual environment, then install Python packages:

```bash
cd backend
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 4. Run the Full Project (Single-Service Mode — Recommended)
From the `nexus-vision/` root directory, start everything (MongoDB index/admin initialization + Flask REST API + Socket.IO + MJPEG streaming + static frontend) with one command:

```bash
python run.py
```
Then open `http://127.0.0.1:5000/login.html` in your browser.

Optional flags:
```bash
python run.py --port 5000       # custom port
python run.py --with-vite       # also launch Vite HMR dev server on :5173
```

### 5. Separate Backend & Frontend Mode (Optional)
If you prefer running database init, backend, and Vite separately:

```bash
python backend/scripts/init_db.py
python backend/app.py
```

And in another terminal:

```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173/login.html` in your browser. Vite proxies `/api`, `/login`, `/logout`, `/video_feed`, `/static`, and `/socket.io` directly to the Flask backend on port `5000`.

### 6. CLI User Management
```bash
python backend/scripts/manage_users.py
python backend/scripts/reset_password.py
```

For static production builds:
```bash
npm run build
```

---

## Running Unit & Integration Tests

```bash
cd backend
pytest -v
```
`test_attendance_and_matching.py` validates paired entry/exit hour calculations and NumPy face matching without needing external models. `test_api.py` runs end-to-end REST & MongoDB aggregation tests against a temporary `nexus_vision_pytest` database (automatically dropped after completion).
