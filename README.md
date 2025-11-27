# ATM-Surveillance
A real-time, AI-powered surveillance web application designed for ATMs to enhance security, detect abnormal events, and automate monitoring. This system processes live video streams, runs multiple deep-learning models, and provides instant alerts through a unified Flask-based backend and web interface.

# 🔍 Features

## 👥 1. Multiple People Detection
Detects and tracks all individuals inside the ATM booth using **YOLO + BoT-SORT**, ensuring no person goes unnoticed.

## 🟩 2. Valid Area Detection
Monitors whether people are inside or outside predefined safe zones using **polygon/ROI validation**.

## 🔫 3. Weapon Detection
Identifies guns, knives, or suspicious weapons using a **dedicated YOLO model**.

## 🔥 4. Fire & Smoke Detection
Detects early **fire/smoke** events to prevent hazards.

## 🧍‍♂️➡️🛑 5. Collapse / Fall Detection
Analyzes **human posture and keypoints** to detect falls, fainting, or collapse events.

## 🚶‍♂️⏳ 6. Loitering Detection
Tracks **time spent** in the ATM booth and flags prolonged or suspicious presence.

## 🌙 7. After-Hours Detection
Monitors entry into the ATM during **restricted hours** and triggers alerts.

## 🎥 8. Camera Tampering / Cover Detection
Identifies sudden **darkness, blocked view, or camera occlusion attempts**.

---

# 🧠 Tech Stack

- **Backend:** Flask, Python  
- **Models:** YOLOv8/YOLOv9, Pose Estimation (keypoints), BoT-SORT tracking  
- **Video Streaming:** OpenCV + Flask Response Generator  
- **Frontend:** HTML / CSS / JavaScript  
- **Utilities:** Shapely (ROI checks), threading for parallel execution, yt-dlp for remote video streams  

---

# 📂 What This System Does

- Processes **live or uploaded ATM footage**  
- Runs **multiple detection pipelines** in parallel  
- Streams **annotated video** to the web UI  
- Saves **output videos** for audit purposes  
- Generates **JSON alerts with timestamps** for integration with security dashboards  

---

# 🏦 Use Cases

- ATM Security Automation  
- Real-time Incident Detection  
- Remote Surveillance Centers  
- Audit Logging & Evidence Collection  
