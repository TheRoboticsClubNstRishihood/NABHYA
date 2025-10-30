from dronekit import connect, VehicleMode, LocationGlobalRelative, Command
import time, subprocess, os, threading
from ultralytics import YOLO
import cv2

# ---------- 1. Start ArduPilot SITL ----------
print("🚁 Starting ArduPilot SITL for QGC Mission + Human Detection (No GUI)...")
sitl_path = os.path.expanduser("~/Desktop/ROBOTICS/DroneSimulation/ardupilot/build/sitl/bin/arducopter")

sitl = subprocess.Popen([
    sitl_path,
    "--model", "quad",
    "--speedup", "1",
    "--serial0", "tcp:127.0.0.1:5760",
    "--defaults", "Tools/autotest/default_params/copter.parm"
])

print("✅ SITL started on tcp:127.0.0.1:5760")

# ---------- 2. Start MAVProxy ----------
print("🔗 Starting MAVProxy...")
mavproxy = subprocess.Popen([
    "mavproxy.py",
    "--master=tcp:127.0.0.1:5760",
    "--out=127.0.0.1:14550",  # QGroundControl
    "--out=127.0.0.1:14551"   # DroneKit
])

print("✅ MAVProxy started - QGC available on tcp:127.0.0.1:14550")
time.sleep(8)

# ---------- 3. Connect DroneKit ----------
print("🔌 Connecting to vehicle...")
vehicle = connect("127.0.0.1:14551", wait_ready=True, timeout=30)
print("✅ Vehicle connected!")

# ---------- YOLO Setup ----------
print("🎯 Loading YOLO model...")
model = YOLO('yolov8m.pt')

# Human detection variables
human_detected = False
human_location = None
detection_lock = threading.Lock()
tracked_ids = set()
total_human_count = 0
mission_paused = False

print("✅ YOLO model loaded")

def detect_humans_thread():
    """Human detection thread - NO GUI VERSION"""
    global human_detected, human_location, tracked_ids, total_human_count
    
    print("📷 Starting human detection (console mode - no camera window)...")
    
    # Try to open camera
    cap = None
    for camera_index in [0, 1, 2]:
        print(f"🔍 Testing camera {camera_index}...")
        cap = cv2.VideoCapture(camera_index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        ret, test_frame = cap.read()
        if ret and test_frame is not None:
            print(f"✅ Camera {camera_index} working! Frame shape: {test_frame.shape}")
            break
        else:
            print(f"❌ Camera {camera_index} failed")
            cap.release()
            cap = None
    
    if cap is None:
        print("❌ No camera found. Simulating human detection for testing...")
        simulate_detection()
        return
    
    print("🎥 Human detection active (no display window - check console for detections)")
    
    frame_count = 0
    detection_count = 0
    last_status_print = time.time()
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Failed to read frame")
                time.sleep(0.1)
                continue
            
            frame_count += 1
            
            try:
                # Run YOLO detection
                results = model(frame, verbose=False)
                
                current_humans = []
                all_detections = []
                
                for r in results:
                    if r.boxes is not None:
                        for box in r.boxes:
                            cls = int(box.cls[0])
                            confidence = float(box.conf[0])
                            class_name = model.names[cls]
                            
                            all_detections.append((class_name, confidence))
                            
                            if class_name == "person" and confidence > 0.3:
                                detection_count += 1
                                print(f"🎯 PERSON DETECTED! Frame: {frame_count}, Confidence: {confidence:.2f}")
                                
                                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                                
                                # Use simple tracking ID
                                track_id = detection_count
                                
                                if track_id not in tracked_ids:
                                    tracked_ids.add(track_id)
                                    total_human_count += 1
                                    print(f"🎯 NEW PERSON! ID: {track_id}, Total humans detected: {total_human_count}")
                                
                                # Estimate position relative to drone
                                current_pos = vehicle.location.global_relative_frame
                                distance = estimate_human_distance(y2 - y1, current_pos.alt)
                                bearing = estimate_human_bearing(x1, x2, frame.shape[1])
                                
                                human_gps = create_waypoint_from_distance_bearing(
                                    current_pos, distance, bearing, current_pos.alt
                                )
                                
                                current_humans.append({
                                    'id': track_id,
                                    'gps': human_gps,
                                    'distance': distance,
                                    'bearing': bearing,
                                    'confidence': confidence
                                })
                                
                                print(f"   📍 Location: {distance:.1f}m at {bearing:.1f}° bearing")
                
                # Update detection state
                with detection_lock:
                    if current_humans:
                        closest_human = min(current_humans, key=lambda h: h['distance'])
                        human_detected = True
                        human_location = closest_human
                        print(f"🚨 ACTIVE DETECTION: ID {closest_human['id']}, Distance: {closest_human['distance']:.1f}m")
                    else:
                        human_detected = False
                        human_location = None
                
                # Print status every 10 seconds
                if time.time() - last_status_print > 10:
                    print(f"📊 Detection Status: Frame {frame_count}, Detections: {detection_count}, Total Humans: {total_human_count}")
                    if all_detections:
                        print(f"   🔍 Recent detections: {all_detections[:3]}")
                    last_status_print = time.time()
                        
            except Exception as e:
                print(f"⚠️ YOLO error: {e}")
            
            time.sleep(0.1)  # Small delay to prevent CPU overload
                
    except Exception as e:
        print(f"❌ Critical detection error: {e}")
    finally:
        print("🔄 Cleaning up camera...")
        if cap:
            cap.release()

def simulate_detection():
    """Simulate human detection for testing when no camera"""
    global human_detected, human_location, total_human_count
    
    print("🤖 Simulating human detection every 20 seconds for testing...")
    print("   This will test the mission interruption logic")
    
    while True:
        time.sleep(20)
        
        # Simulate a human detection
        current_pos = vehicle.location.global_relative_frame
        simulated_gps = create_waypoint_from_distance_bearing(current_pos, 15, 45, current_pos.alt)
        
        with detection_lock:
            total_human_count += 1
            human_detected = True
            human_location = {
                'id': total_human_count,
                'gps': simulated_gps,
                'distance': 15,
                'bearing': 45,
                'confidence': 0.85
            }
        
        print(f"🤖 SIMULATED HUMAN DETECTED! ID: {total_human_count}, Distance: 15m, Bearing: 45°")
        
        # Keep detection active for 3 seconds
        time.sleep(3)
        
        with detection_lock:
            human_detected = False
            human_location = None
        
        print("🤖 Simulated detection cleared")

def estimate_human_distance(pixel_height, drone_altitude):
    """Estimate distance to human based on pixel height"""
    if pixel_height > 0:
        distance = (1.7 * 500) / pixel_height  # 1.7m average human, 500px focal length
        return max(5, min(distance, 50))  # Clamp between 5-50m
    return 20

def estimate_human_bearing(x1, x2, frame_width):
    """Estimate bearing to human based on position in frame"""
    center_x = (x1 + x2) / 2
    offset_from_center = center_x - (frame_width / 2)
    bearing_offset = (offset_from_center / frame_width) * 60  # 60° FOV
    return bearing_offset

def create_waypoint_from_distance_bearing(current_location, distance_meters, bearing_degrees, altitude=None):
    """Create GPS waypoint from distance and bearing"""
    import math
    
    bearing_rad = math.radians(bearing_degrees)
    lat_change = (distance_meters * math.cos(bearing_rad)) / 111139
    lon_change = (distance_meters * math.sin(bearing_rad)) / (111139 * math.cos(math.radians(current_location.lat)))
    
    new_lat = current_location.lat + lat_change
    new_lon = current_location.lon + lon_change
    new_alt = altitude if altitude is not None else current_location.alt
    
    return LocationGlobalRelative(new_lat, new_lon, new_alt)

def get_distance_metres(loc1, loc2):
    """Calculate distance between two GPS locations"""
    import math
    dlat = loc2.lat - loc1.lat
    dlong = loc2.lon - loc1.lon
    return math.sqrt((dlat*111139)**2 + (dlong*111139)**2)

def mission_monitor_thread():
    """Monitor QGC mission and handle human detection interruptions"""
    global mission_paused, human_detected, human_location
    
    print("🎯 Mission monitor started - watching for AUTO mode and human interruptions")
    
    while True:
        try:
            # Check if we're in AUTO mode (mission mode)
            if vehicle.mode.name == "AUTO":
                
                # Check for human detection
                with detection_lock:
                    if human_detected and human_location and not mission_paused:
                        human = human_location
                        print(f"\n🚨 HUMAN DETECTED DURING MISSION!")
                        print(f"   🆔 Human ID: {human['id']}")
                        print(f"   📏 Distance: {human['distance']:.1f}m")
                        print(f"   🧭 Bearing: {human['bearing']:.1f}°")
                        print(f"   🎯 Confidence: {human['confidence']:.2f}")
                        
                        # Pause mission by switching to GUIDED mode
                        print("⏸️  PAUSING MISSION to investigate human...")
                        mission_paused = True
                        vehicle.mode = VehicleMode("GUIDED")
                        
                        # Wait for mode change
                        while vehicle.mode.name != "GUIDED":
                            time.sleep(0.1)
                        
                        print(f"✅ Switched to GUIDED mode")
                        
                        # Fly to human location
                        print(f"🚁 Flying to human location...")
                        print(f"   📍 Target: lat={human['gps'].lat:.6f}, lon={human['gps'].lon:.6f}")
                        vehicle.simple_goto(human['gps'])
                        
                        # Wait until close to human
                        approach_start = time.time()
                        while True:
                            current_dist = get_distance_metres(
                                vehicle.location.global_relative_frame, 
                                human['gps']
                            )
                            print(f"   📏 Distance to human: {current_dist:.1f}m")
                            
                            if current_dist < 5.0 or (time.time() - approach_start) > 30:  # Within 5m or timeout
                                break
                            time.sleep(2)
                        
                        # Hover for 5 seconds
                        print(f"🔍 INVESTIGATING human ID {human['id']} for 5 seconds...")
                        hover_start = time.time()
                        while time.time() - hover_start < 5:
                            remaining = 5 - (time.time() - hover_start)
                            current_dist = get_distance_metres(
                                vehicle.location.global_relative_frame, 
                                human['gps']
                            )
                            print(f"   🔍 Hovering near human (distance: {current_dist:.1f}m) - {remaining:.1f}s remaining")
                            time.sleep(1)
                        
                        # Resume mission
                        print("✅ Investigation complete. RESUMING QGC MISSION...")
                        vehicle.mode = VehicleMode("AUTO")
                        
                        # Wait for mode change back to AUTO
                        while vehicle.mode.name != "AUTO":
                            time.sleep(0.1)
                        
                        mission_paused = False
                        print("🚀 Mission resumed in AUTO mode")
                        
                        # Clear detection to avoid repeated triggers
                        human_detected = False
                        human_location = None
                        
                        time.sleep(3)  # Brief pause before continuing monitoring
            
            time.sleep(1)  # Check every second
            
        except Exception as e:
            print(f"❌ Mission monitor error: {e}")
            time.sleep(2)

# ---------- Start Threads ----------
print("🚀 Starting detection and mission monitoring...")

# Start human detection thread
detection_thread = threading.Thread(target=detect_humans_thread, daemon=True)
detection_thread.start()

# Start mission monitoring thread
mission_thread = threading.Thread(target=mission_monitor_thread, daemon=True)
mission_thread.start()

# ---------- Main Loop ----------
print("\n" + "="*60)
print("🎮 QGC MISSION + HUMAN DETECTION READY (NO GUI)")
print("="*60)
print("📱 QGroundControl Setup:")
print("   1. Open QGroundControl")
print("   2. Connect to tcp://127.0.0.1:14550")
print("   3. Plan your mission using QGC")
print("   4. Upload mission to vehicle")
print("   5. Switch to AUTO mode to start mission")
print("")
print("🎯 Human Detection:")
print("   • Running in background (no camera window)")
print("   • Detections shown in console")
print("   • Mission automatically pauses when human found")
print("   • Drone investigates for 5 seconds")
print("   • Mission resumes automatically")
print("")
print("⌨️  Controls:")
print("   • Press Ctrl+C to stop everything")
print("="*60)

try:
    while True:
        # Display detailed status every 15 seconds
        print(f"\n📊 System Status:")
        print(f"   🚁 Mode: {vehicle.mode.name}")
        print(f"   ⚡ Armed: {vehicle.armed}")
        print(f"   ⏸️  Mission Paused: {mission_paused}")
        print(f"   👥 Humans Detected: {total_human_count}")
        print(f"   📍 Position: lat={vehicle.location.global_relative_frame.lat:.6f}, lon={vehicle.location.global_relative_frame.lon:.6f}")
        print(f"   🏔️  Altitude: {vehicle.location.global_relative_frame.alt:.1f}m")
        print(f"   🔋 Battery: {vehicle.battery.voltage:.1f}V")
        
        time.sleep(15)
        
except KeyboardInterrupt:
    print("\n🛑 Shutting down...")

# ---------- Cleanup ----------
print("🔄 Cleaning up...")
try:
    vehicle.close()
    sitl.terminate()
    mavproxy.terminate()
except:
    pass

print("✅ Shutdown complete!")
