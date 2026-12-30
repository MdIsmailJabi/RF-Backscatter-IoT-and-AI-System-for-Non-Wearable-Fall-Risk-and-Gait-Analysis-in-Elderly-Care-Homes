# RF-Backscatter IoT and AI System for Non-Wearable Fall-Risk and Gait Analysis in Elderly Care Homes
## Run on Windows

Install Python 3.12 (with the Python Launcher) and Node.js LTS. Copy the project source folder to the other computer; virtual environments are machine-specific and do not need to be copied. From the project folder run `setup.bat` once, then `run.bat`. Open http://127.0.0.1:8081/. To use another port, run `run.bat 8082`.

The setup script creates its Python environment under your user profile and installs Python and Three.js dependencies from `requirements.txt` and `package-lock.json`.

For manual setup, run `py -3.12 -m venv .venv`, `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`, and `npm install`. Start the app with `.\.venv\Scripts\python.exe -m uvicorn app:create_app --factory --host 127.0.0.1 --port 8081`.

Run tests with `.\.venv\Scripts\python.exe -m pytest -q`; run the command-line demo with `.\.venv\Scripts\python.exe demo.py`.

Open http://127.0.0.1:8081/ for the home page, http://127.0.0.1:8081/login for caregiver sign-in, or http://127.0.0.1:8081/dashboard for the live dashboard.

The dashboard opens an interactive 3D elder-care room. Drag to orbit and scroll to zoom. The automatic tour animates walking, shuffling, unsteady walking, falling, sitting, and sleeping; choose an activity to hold and inspect it. Each selected movement generates a matching synthetic CSI window for the classifier. The selected fall scenario always creates a critical demo alert so it can be exercised reliably; the classifier's prediction remains separately visible and is not overwritten.

Flow: 3D activity scenario -> multipath CSI simulator -> ground truth stripped -> windowed features -> SVM -> alert rules -> SQLite/REST -> live dashboard.

The character and room are visual simulations; CSI is synthetic and is not captured from a person. The app does not connect to a real sensor or emergency service. Alerts are recorded in the caregiver dashboard only.

Real hardware: implement `HardwareCsiSource.frames` in `sim.py` and use it in `Engine.run`. Then collect real labelled data, retrain, and revisit the features; simulated accuracy does not carry over to a real room.

Not included yet: 1D-CNN, docker-compose, MQTT/WebSocket broker, risk score, metrics, or real-time sensor integration. Features use amplitude only.
