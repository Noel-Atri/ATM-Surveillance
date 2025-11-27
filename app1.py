from flask import Flask, render_template, Response, request, jsonify
from flask_cors import CORS
import cv2
import numpy as np
from ultralytics import YOLO
import threading
import queue
from datetime import datetime
import os
from collections import deque, defaultdict
import json
import yt_dlp
import uuid
from shapely.geometry import Polygon, box as shapely_box
import time

app = Flask(__name__)
app.secret_key = 'your-secret-key-here'
CORS(app)

# Configuration
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Constants for output
OUTPUT_WIDTH = 640
OUTPUT_HEIGHT = 480
BUFFER_SIZE = 40  # Buffer 30 frames before starting display
MIN_BUFFER_SIZE = 20  # Minimum frames to keep in buffer

# Global variables
video_sources = {}
processing_threads = {}
device = 'cuda' 

# Load YOLOv8 models
print("[INFO] Loading models...")
try:
    pose_model = YOLO('yolov8n-pose.pt').to(device)
    print("[INFO] Posture model loaded")
except Exception as e:
    print(f"[ERROR] Loading posture model: {e}")
    pose_model = None

try:
    anomaly_model = YOLO('/home/ubuntu/train_atm/runs/detect/train10/weights/best.pt').to(device) 
    print("[INFO] Anomaly detection model loaded")
except Exception as e:
    print(f"[ERROR] Loading anomaly model: {e}")
    anomaly_model = None

try:
    fire_model = YOLO('fire_smoke_gt.pt').to(device)  # weaapon model
    print("[INFO] Fire detection model loaded")
except Exception as e:
    print(f"[ERROR] Loading Fire model: {e}")
    fire_model = None

# Tracker configuration
tracker_yaml = "botsort.yaml"


class VideoProcessor:
    def __init__(self, source, session_id, config):
        self.source = source
        self.session_id = session_id
        self.config = config
        self.cap = None
        self.running = False
        
        # Frame buffering system
        self.frame_buffer = deque(maxlen=BUFFER_SIZE)
        self.buffer_ready = False
        self.buffer_lock = threading.Lock()
        
        # Alert system
        self.alert_queue = queue.Queue()
        self.alert_cooldown = {}
        
        # Tracking and state variables
        
        self.person_tracks = {}
        self.person_prev_hip_y = defaultdict(float)
        self.person_prev_hip_center = defaultdict(lambda: np.array([0, 0]))
        self.prev_torso_len={}
        self.prev_head_y = {}
        self.head_down_state = defaultdict(lambda: [])
        self.person_states = defaultdict(list)
        
        # Camera tampering detection
        self.prev_gray = None
        self.cover_persistence = 0
        self.cover_alert_threshold = 10
        
        # Performance metrics
        self.fps_start_time = time.time()
        self.fps_frame_count = 0
        self.current_fps = 0
        self.processing_fps = 0

    def initialize_capture(self):
        """Initialize video capture based on source type (local, RTSP, HTTP, YouTube)"""
        try:
            # ----- RTSP -----
            if self.source.startswith("rtsp://"):
                print("[INFO] RTSP stream detected.")
                self.cap = cv2.VideoCapture(self.source)

            # ----- HTTP/HTTPS -----
            elif self.source.startswith("http://") or self.source.startswith("https://"):
                if 'youtube.com' in self.source or 'youtu.be' in self.source:
                    print("[INFO] YouTube source detected — fetching live stream URL.")

                    ydl_opts = {
                        'quiet': True,
                        'no_warnings': True,
                        'skip_download': True,
                        'format': 'best[ext=mp4]/best'
                    }

                    try:
                        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                            info = ydl.extract_info(self.source, download=False)

                        # ---- FIRST TRY (your original working method) ----
                        stream_url = info.get("url", None)

                        # ---- FALLBACK IF DIRECT URL IS MISSING ----
                        if not stream_url:
                            print("[WARN] Direct URL missing — selecting from formats instead.")
                            formats = info.get("formats", [])
                            for f in formats:
                                # Prefer progressive MP4 with audio+video
                                if (
                                    f.get("ext") == "mp4" and 
                                    f.get("acodec") != "none" and 
                                    f.get("vcodec") != "none"
                                ):
                                    stream_url = f.get("url")
                                    break

                            # If still not found → take ANY working URL
                            if not stream_url:
                                for f in formats:
                                    if f.get("url"):
                                        stream_url = f.get("url")
                                        break

                        # ---- FAIL CLEANLY IF STILL NOTHING ----
                        if not stream_url:
                            print("[ERROR] No usable YouTube stream URL found.")
                            return False

                        print(f"[INFO] Selected YouTube stream: {stream_url[:70]}...")
                        self.cap = cv2.VideoCapture(stream_url)

                    except Exception as e:
                        print(f"[ERROR] YouTube extraction failed: {e}")
                        return False

                # ----- Regular HTTP video -----
                else:
                    print("[INFO] HTTP video source detected.")
                    self.cap = cv2.VideoCapture(self.source)

            # ----- LOCAL FILE -----
            else:
                print("[INFO] Local file detected.")
                self.cap = cv2.VideoCapture(self.source)

            # ----- Validate capture -----
            if not self.cap or not self.cap.isOpened():
                print("[ERROR] Failed to open video source.")
                return False

            # Read a test frame to confirm it's valid
            ret, test_frame = self.cap.read()

            if not ret or test_frame is None:
                print("[ERROR] Video opened but no frames received (black screen problem).")
                return False

            print(f"[INFO] Video source initialized successfully. Frame shape = {test_frame.shape}")
            return True

        except Exception as e:
            print(f"[ERROR] Exception in initialize_capture: {e}")
            return False

    def draw_text(self, img, text, pos, color=(0, 0, 255), scale=0.4, thickness=1):
        """Draw text with black background for visibility"""
        (text_width, text_height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
        x, y = pos
        cv2.rectangle(img, (x, y - text_height - 4), (x + text_width, y + 2), (0, 0, 0), -1)
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)
        
    def is_person_fallen_smooth(self, person_id, keypoints, bbox=None):
        if keypoints is None:
            return False

        try:
            # Keypoint indices
            HEAD = 0
            L_SH, R_SH = 5, 6
            L_HIP, R_HIP = 11, 12

            # Must have shoulders visible at minimum
            if np.any(np.isnan(keypoints[[L_SH, R_SH]])):
                return False

            shoulder_center = np.mean(keypoints[[L_SH, R_SH]], axis=0)

            hips_available = not np.any(np.isnan(keypoints[[L_HIP, R_HIP]]))
            if hips_available:
                hip_center = np.mean(keypoints[[L_HIP, R_HIP]], axis=0)
            else:
                hip_center = None

            # ========== 1. Angle fall (normal case, hips visible) ==========
            angle_fallen = False
            if hips_available:
                vec = shoulder_center - hip_center
                angle_from_vertical = np.degrees(np.arctan2(abs(vec[0]), abs(vec[1])))
                angle_fallen = angle_from_vertical > 50

            # ========== 2. Torso collapse (shortening) ==========
            torso_collapse = False
            if hips_available:
                torso_len = abs(shoulder_center[1] - hip_center[1])
                prev_len = self.prev_torso_len.get(person_id, torso_len)
                self.prev_torso_len[person_id] = torso_len
                torso_collapse = torso_len < 0.6 * prev_len

            # ========== 3. Bounding-box flattening ==========
            flattened = False
            if bbox is not None:
                _, _, w, h = bbox
                if w > 0:
                    aspect = h / w
                    flattened = aspect < 0.75

            # ===== 4. Head-drop detection =====
            head_available = not np.any(np.isnan(keypoints[HEAD]))
            head_fallen = False

            if head_available:
                head_y = keypoints[HEAD][1]
                prev_head_y = self.prev_head_y.get(person_id, head_y)

                # Condition A — sudden drop
                head_dropped_fast = (head_y - prev_head_y) > 12   # you can tune this

                # Store for next frame
                self.prev_head_y[person_id] = head_y

                # Condition B — head remains low for multiple frames
                
                head_is_low = head_y > (prev_head_y + 5)          # not relative to shoulder!
                
                # Append state
                self.head_down_state[person_id].append(head_is_low)
                if len(self.head_down_state[person_id]) > 15:
                    self.head_down_state[person_id] = self.head_down_state[person_id][-15:]

                # If head was down for many frames → fall likely
                head_stayed_low = sum(self.head_down_state[person_id]) > 15

                head_fallen = head_dropped_fast and head_stayed_low


            # ========== Combine all fall conditions ==========
            fallen_now = (
                angle_fallen or
                flattened or
                torso_collapse or
                head_fallen       
            )

            # ========== Temporal smoothing ==========
            self.person_states[person_id].append(fallen_now)
            if len(self.person_states[person_id]) > 15:
                self.person_states[person_id] = self.person_states[person_id][-15:]

            return sum(self.person_states[person_id]) > 8

        except Exception as e:
            print("Fall detection error:", e)
            return False


    def detect_camera_tampering(self, frame):
        """Detect camera tampering or lighting anomalies"""
        if frame is None or not frame.size:
            return False, None

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        mean_brightness = np.mean(gray)
        std_brightness = np.std(gray)
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size

        diff_score = 0
        if self.prev_gray is not None:
            diff = cv2.absdiff(gray, self.prev_gray)
            diff_score = np.mean(diff)

        self.prev_gray = gray.copy()

        cover_flag = False
        reason = None

        if mean_brightness < 35 and std_brightness < 20:
            cover_flag = True
            reason = "Camera Covered"
        elif mean_brightness > 230 and std_brightness < 20:
            cover_flag = True
            reason = "Extreme Brightness"
        elif edge_density < 0.01:
            cover_flag = True
            reason = "Camera Obstructed"
        elif diff_score < 2 and edge_density < 0.015:
            cover_flag = True
            reason = "Camera Frozen"

        if cover_flag:
            self.cover_persistence += 1
        else:
            self.cover_persistence = max(0, self.cover_persistence - 1)

        if self.cover_persistence > self.cover_alert_threshold:
            return True, reason

        return False, None

    def is_after_hours(self):
        """Check if current time is after business hours"""
        if not self.config.get('after_hours_enabled', False):
            return False

        current_hour = datetime.now().hour
        start = int(self.config.get('after_hours_start', 22))
        end = int(self.config.get('after_hours_end', 6))

        if start <= end:
            return (current_hour >= start) and (current_hour < end)
        else:
            return (current_hour >= start) or (current_hour < end)

    def send_alert(self, alert_type, details):
        """Send alert with cooldown mechanism"""
        current_time = datetime.now()
        
        if alert_type in self.alert_cooldown:
            if (current_time - self.alert_cooldown[alert_type]).seconds < 5:
                return

        self.alert_cooldown[alert_type] = current_time
        alert = {
            'type': alert_type,
            'timestamp': current_time.isoformat(),
            'details': details
        }
        self.alert_queue.put(alert)

    def process_frame(self, frame):
        """Main inference pipeline - processes frame with all detections"""
        h, w = frame.shape[:2]
        violations = []
        
        h, w = OUTPUT_HEIGHT, OUTPUT_WIDTH

        # Calculate processing FPS
        self.fps_frame_count += 1
        elapsed = time.time() - self.fps_start_time
        if elapsed > 1.0:
            self.processing_fps = self.fps_frame_count / elapsed
            self.fps_frame_count = 0
            self.fps_start_time = time.time()

        # Camera tampering detection
        alert, reason = self.detect_camera_tampering(frame)
        if alert and self.config.get('camera_cover_detection', True):
            violations.append(reason)
            self.send_alert('camera_tampering', reason)

        # Person detection with tracking
        persons = []
        if pose_model is not None:
            try:
                track_results = pose_model.track(
                    source=frame,
                    conf=0.35,
                    iou=0.6,
                    imgsz=640,   
                    classes=[0],  # person only
                    persist=True,
                    verbose=False,
                    tracker=tracker_yaml
                )
                if len(track_results) and track_results[0].boxes is not None:
                    boxes = track_results[0].boxes.xyxy.cpu().numpy()
                    ids   = track_results[0].boxes.id
                    ids   = ids.cpu().numpy().astype(int) if ids is not None else np.arange(len(boxes))

                    if hasattr(track_results[0], "keypoints"):
                        all_keypoints = track_results[0].keypoints.xy.cpu().numpy()
                    else:
                        all_keypoints = None

                    for i, box in enumerate(boxes):
                        x1, y1, x2, y2 = map(int, box[:4])
                        pid = ids[i]
                        cx, cy = (x1 + x2)//2, (y1 + y2)//2
                        keypoints = all_keypoints[i] if all_keypoints is not None else None
                        persons.append((pid, (x1, y1, x2, y2), keypoints))

            except Exception as e:
                print(f"[ERROR] Person tracking: {e}")

        # Multiple persons check
        if len(persons) > 1 and self.config.get('multiple_people_detection', True):
            violations.append("Multiple Persons Detected")
            self.send_alert('multiple_people', f'{len(persons)} people detected')

        # After hours check
        if self.is_after_hours() and len(persons) > 0:
            violations.append("After Hours Entry")
            self.send_alert('after_hours', 'Person detected after hours')

        # Draw restricted area
        restricted_polygon = self.config.get('restricted_area')
        if restricted_polygon and len(restricted_polygon) == 4:
            # Scale polygon coordinates to output size
            scaled_polygon = [[int(p[0] * OUTPUT_WIDTH / 640), int(p[1] * OUTPUT_HEIGHT / 480)] 
                            for p in restricted_polygon]
            poly_np = np.array(scaled_polygon, np.int32)
            cv2.polylines(frame, [poly_np], True, (0, 165, 255), 2)
            topmost_y = np.min(poly_np[:, 1])
            center_x = int(np.mean(poly_np[:, 0]))
            self.draw_text(frame, "Valid Area", (center_x - 40, max(10, topmost_y - 10)), (0, 165, 255))

        # Process each person
        for pid, (x1, y1, x2, y2), keypoints in persons:
            cx, cy = (x1 + x2)//2, (y1 + y2)//2
            color = (0, 255, 0)
            label = f"Person"


            # Restricted area check
            if restricted_polygon:
                try:
                    scaled_polygon = [[int(p[0] * OUTPUT_WIDTH / 640), int(p[1] * OUTPUT_HEIGHT / 480)] 
                                    for p in restricted_polygon]
                    restricted_poly = Polygon(scaled_polygon)
                    person_box = shapely_box(x1, y1, x2, y2)
                    
                    if restricted_poly.intersects(person_box):
                        intersection_area = restricted_poly.intersection(person_box).area
                        overlap_ratio = intersection_area / person_box.area
                    else:
                        overlap_ratio = 0.0

                    if overlap_ratio < 0.2:
                        color = (0, 0, 255)
                        label = "Outside Region"
                        violations.append("Person Outside Boundary")
                        self.send_alert('Person Outside the Valid Area', f'Person {pid} outside the valid area')
                except Exception as e:
                    print(f"[ERROR] Polygon check: {e}")

            # Loitering detection
            if pid not in self.person_tracks:
                self.person_tracks[pid] = {
                    'positions': deque(maxlen=50),
                    'time': datetime.now()
                }
            self.person_tracks[pid]['positions'].append((cx, cy))

            if len(self.person_tracks[pid]['positions']) > 20 and self.config.get('loitering_detection', True):
                positions = list(self.person_tracks[pid]['positions'])
                movements = [np.linalg.norm(np.array(positions[k]) - np.array(positions[k-1]))
                           for k in range(1, len(positions))]
                avg_movement = np.mean(movements) if movements else 0
                
                time_diff = (datetime.now() - self.person_tracks[pid]['time']).seconds
                if avg_movement < 5 and time_diff > 30:
                    violations.append(f"Loitering ID {pid}")
                    self.send_alert('loitering', f'Person {pid} loitering detected')

            # Fall detection
            if pose_model is not None and self.config.get('collapsed_detection', True):
                try:

                    fallen = False
                    if keypoints is not None:
                        bbox_dims = [x1, y1, (x2-x1), (y2-y1)]
                        fallen = self.is_person_fallen_smooth(pid, keypoints, bbox_dims)

                    if fallen:
                        label = "Collapsed"
                        color = (0, 0, 255)
                        violations.append("Person Collapsed")
                        self.send_alert('person_collapsed', f'Person {pid} collapsed')
                    else:
                        label = f"Person"
                except Exception as e:
                    print(f"[ERROR] Fall detection: {e}")

            # Draw person box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            self.draw_text(frame, label, (x1, y1 - 10), color)
            
        # Weapon and fire  detection 
        if anomaly_model is not None and self.config.get('weapon_detection', True):
            try:
                result = anomaly_model(frame, conf=0.69, verbose=False)
                allowed_classes = {0,1,3}  # Gun,knife and fire

                if len(result) and hasattr(result[0], "boxes"):
                    boxes = result[0].boxes.xyxy.cpu().numpy()
                    cls = result[0].boxes.cls.cpu().numpy()
                    for i, box in enumerate(boxes):
                        cls_id = int(cls[i])
                        if cls_id not in allowed_classes:
                            continue
                        
                        label = anomaly_model.names.get(cls_id, "Weapon")
                        x1, y1, x2, y2 = map(int, box[:4])
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 125, 255), 2)
                        violations.append(f"{label.capitalize()} Detected")
                        self.send_alert('weapon', f'{label} detected')
            except Exception as e:
                print(f"[ERROR] Anomaly detection: {e}")
        

        # Display violations and info
        if violations:
            unique_violations = list(set([v for v in violations if isinstance(v, str)]))
            violation_text = " | ".join(unique_violations[:3])
            self.draw_text(frame, violation_text, (10, 30), (0, 0, 255), 0.5, 2)
        else:
            self.draw_text(frame, "Normal", (10, 30), (0, 255, 0), 0.5, 2)

        # Display info
        self.draw_text(frame, f"Count: {len(persons)}", (w - 120, 30), (255, 255, 0), 0.4)
        self.draw_text(frame, f"FPS: {self.processing_fps:.1f}", (w - 120, 50), (255, 255, 0), 0.4)
        
        # Timestamp
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        self.draw_text(frame, timestamp, (10, h - 15), (255, 255, 255), 0.4)

        return frame

    def run(self):
        """Main processing loop with frame buffering"""
        if not self.initialize_capture():
            print(f"[ERROR] Failed to initialize capture for session {self.session_id}")
            return

        self.running = True
        print(f"[INFO] Session {self.session_id} started - Buffering frames...")
        
        frame_count = 0
        
        while self.running:
            ret, frame = self.cap.read()
            if frame is None or not hasattr(frame, "shape"):
                print("[WARNING] Empty or invalid frame skipped")
                time.sleep(0.01)
                continue
            frame = cv2.resize(frame, (640, 480))  # immediately
            if not ret:
                print("[INFO] End of stream")
                break
            
            frame_count += 1
            
            # Process frame
            try:
                processed_frame = self.process_frame(frame)
                
                # Add to buffer
                with self.buffer_lock:
                    self.frame_buffer.append(processed_frame)
                    
                    # Mark buffer as ready once we have enough frames
                    if not self.buffer_ready and len(self.frame_buffer) >= MIN_BUFFER_SIZE:
                        self.buffer_ready = True
                        print(f"[INFO] Buffer ready - Starting stream display ({len(self.frame_buffer)} frames buffered)")
                
            except Exception as e:
                print(f"[ERROR] Frame processing error: {e}")
                continue
            
            # Small sleep to prevent CPU overload
            time.sleep(0.001)
        
        self.cap.release()
        print(f"[INFO] Session {self.session_id} stopped after {frame_count} frames")

    def stop(self):
        """Stop processing"""
        self.running = False
        self.buffer_ready = False

    def get_frame(self):
        """Get frame from buffer for streaming"""
        if not self.buffer_ready:
            return None
        
        with self.buffer_lock:
            if len(self.frame_buffer) > 0:
                # Pop from front of buffer for smooth playback
                return self.frame_buffer.popleft()
        
        return None

    def get_alerts(self):
        """Get all pending alerts"""
        alerts = []
        while not self.alert_queue.empty():
            try:
                alerts.append(self.alert_queue.get_nowait())
            except queue.Empty:
                break
        return alerts


# ===== FLASK ROUTES =====

@app.route('/')
def index():
    try:
        with open('index.html', 'r', encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        return "Error: index.html not found. Please ensure the file exists in the same directory as app.py", 404


@app.route('/start_stream', methods=['POST'])
def start_stream():
    data = request.json
    source_type = data.get('source_type')
    source_value = data.get('source_value')
    config = data.get('config', {})
    session_id = str(uuid.uuid4())

    if source_type in ['youtube', 'rtsp', 'file']:
        source = source_value
    else:
        return jsonify({'error': 'Invalid source type'}), 400

    processor = VideoProcessor(source, session_id, config)
    video_sources[session_id] = processor
    
    thread = threading.Thread(target=processor.run, daemon=True)
    thread.start()
    processing_threads[session_id] = thread

    return jsonify({'session_id': session_id, 'status': 'started'})


@app.route('/upload_video', methods=['POST'])
def upload_video():
    """Upload local video file"""
    if 'video' not in request.files:
        return jsonify({'error': 'No video file'}), 400
    
    file = request.files['video']
    config = json.loads(request.form.get('config', '{}'))
    
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    # Save file
    filename = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(filename)
    
    # Generate session ID
    session_id = str(uuid.uuid4())
    
    # Create processor
    processor = VideoProcessor(filename, session_id, config)
    video_sources[session_id] = processor
    
    # Start processing thread
    thread = threading.Thread(target=processor.run, daemon=True)
    thread.start()
    processing_threads[session_id] = thread
    
    return jsonify({'session_id': session_id, 'status': 'started'})

@app.route('/video_feed/<session_id>')
def video_feed(session_id):
    """Video streaming route - streams buffered frames"""
    def generate():
        processor = video_sources.get(session_id)
        if not processor:
            return
        
        # NEW: Wait for FIRST actual frame instead of buffer_ready flag
        timeout = time.time() + 10  # wait max 10 seconds
        while len(processor.frame_buffer) == 0 and processor.running:
            if time.time() > timeout:
                print(f"[ERROR] Timeout waiting for first frame for session {session_id}")
                return
            time.sleep(0.05)

        print(f"[INFO] Starting stream for session {session_id}")

        # Normal streaming loop
        while processor.running or len(processor.frame_buffer) > 0:
            frame = processor.get_frame()

            if frame is not None:
                ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if ret:
                    frame_bytes = buffer.tobytes()
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            else:
                # No frame available
                time.sleep(0.03)

    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/get_alerts/<session_id>')
def get_alerts(session_id):
    """Get alerts for session"""
    processor = video_sources.get(session_id)
    if processor:
        return jsonify({'alerts': processor.get_alerts()})
    return jsonify({'alerts': []})


@app.route('/update_config/<session_id>', methods=['POST'])
def update_config(session_id):
    """Update configuration for session"""
    processor = video_sources.get(session_id)
    if processor:
        config = request.json
        processor.config.update(config)
        return jsonify({'status': 'updated'})
    return jsonify({'error': 'Session not found'}), 404


@app.route('/stop_stream/<session_id>', methods=['POST'])
def stop_stream(session_id):
    """Stop video processing"""
    processor = video_sources.get(session_id)
    if processor:
        processor.stop()
        thread = processing_threads.get(session_id)
        if thread:
            thread.join(timeout=2)
        del video_sources[session_id]
        processing_threads.pop(session_id, None)
        return jsonify({'status': 'stopped'})
    return jsonify({'error': 'Session not found'}), 404


if __name__ == '__main__':
    print("[INFO] Starting ATM Security Flask App...")
    print(f"[INFO] Output resolution: {OUTPUT_WIDTH}x{OUTPUT_HEIGHT}")
    print(f"[INFO] Buffer size: {BUFFER_SIZE} frames")
    app.run(debug=False, threaded=True, host='0.0.0.0', port=5011)