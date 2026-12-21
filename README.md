# AI MotionGuard

AI MotionGuard is a camera-based dashboard for monitoring sports injury risk using body pose tracking.

## Features
- Live camera feed with full-body pose tracking
- Joint-level risk indicators
- Risk scores and history
- Voice advice

## Setup
1. Install the Python packages:
   `pip install -r requirements.txt`
2. Keep `pose_landmarker_full.task` in the project root.
3. Start the app: `python app.py`
4. Open `http://127.0.0.1:5000` in your browser.

## Note
This is a prototype. Risk scores are not medical diagnoses.
