# Hand-Controlled Snake Game

This project is a simple Snake game controlled by real hand movements using your webcam.

Features
- Uses MediaPipe + OpenCV to detect hand landmarks.
- Points the snake direction using the vector from wrist to index finger tip.
- Pygame renders the snake game. Keyboard fallback (arrow keys / WASD) available.

Requirements
- Python 3.8+
- A webcam

Install
1. Create/activate a virtual environment (recommended):

   python -m venv venv
   .\venv\Scripts\Activate.ps1

2. Install dependencies:

   pip install -r requirements.txt

Run
1. From the project folder run:

   python snake_hand_control.py

Notes and tips
- The script opens two windows by default: the Pygame game window and an OpenCV camera preview with landmarks.
- If you prefer not to see the camera preview, set `show_cam=False` in `snake_hand_control.py` (variable in main()).
- If hand is not detected, the snake will keep its last direction; keyboard input can override it.

Troubleshooting
- On Windows, installing MediaPipe via pip may require a compatible Python version (3.8-3.10). If pip install fails, consider installing a supported Python version or consult MediaPipe docs.
