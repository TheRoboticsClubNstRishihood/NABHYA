from dronekit import connect, VehicleMode, LocationGlobalRelative, Command
import time, subprocess, os, threading
from pymavlink import mavutil
from ultralytics import YOLO
import cv2

# ---------- 1. Start ArduPilot SITL ----------
print("🚁 Starting ArduPilot SITL for QGC Mission + Human Detection...")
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
    """Human detection thread with enhanced debugging"""
    global human_detected, human_location, tracked_ids, total_human_count
    
    print("📷 Starting human detection with debugging...")
    
    # Try to open camera with detailed testing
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
        # Simulate detection every 15 seconds for testing
        simulate_detection()
        return
    
    print("🎥 Human detection active in background mode (no display window).")
    
    frame_count = 0
    detection_count = 0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Failed to read frame")
                time.sleep(0.1)
                continue
            
            frame_count += 1
            
            # Show frame info every 100 frames
            if frame_count % 100 == 0:
                print(f"📊 Frame {frame_count}: Detection attempts: {detection_count}")
            
            try:
                # First try simple detection without tracking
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
                            
                            if class_name == "person" and confidence > 0.3:  # Lower threshold for testing
                                detection_count += 1
                                print(f"🎯 PERSON DETECTED! Confidence: {confidence:.2f}")
                                
                                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                                
                                # Use simple tracking ID (just use detection count)
                                track_id = detection_count
                                
                                if track_id not in tracked_ids:
                                    tracked_ids.add(track_id)
                                    total_human_count += 1
                                    print(f"🎯 New person! ID: {track_id}, Total: {total_human_count}")
                                
                                # Estimate position relative to drone (with GPS safety check)
                                try:
                                    current_pos = vehicle.location.global_relative_frame
                                    if current_pos.lat is None or current_pos.lon is None:
                                        print("⚠️ GPS not ready, skipping human position calculation")
                                        continue
                                    
                                    distance = estimate_human_distance(y2 - y1, current_pos.alt or 10)
                                    bearing = estimate_human_bearing(x1, x2, frame.shape[1])
                                    
                                    human_gps = create_waypoint_from_distance_bearing(
                                        current_pos, distance, bearing, current_pos.alt or 10
                                    )
                                except Exception as gps_error:
                                    print(f"⚠️ GPS error in human detection: {gps_error}")
                                    continue
                                
                                current_humans.append({
                                    'id': track_id,
                                    'gps': human_gps,
                                    'distance': distance,
                                    'bearing': bearing,
                                    'confidence': confidence
                                })
                                
                                # No drawing needed for background mode
                                pass
                
                # Show all detections for debugging
                if frame_count % 30 == 0 and all_detections:
                    print(f"🔍 All detections: {all_detections[:5]}")  # Show first 5
                
                # Update detection state
                with detection_lock:
                    if current_humans:
                        closest_human = min(current_humans, key=lambda h: h['distance'])
                        human_detected = True
                        human_location = closest_human
                        print(f"🚨 Human detection active: ID {closest_human['id']}, Distance: {closest_human['distance']:.1f}m")
                    else:
                        human_detected = False
                        human_location = None
                        
            except Exception as e:
                print(f"⚠️ YOLO error: {e}")
            
            # Background mode - no display needed
            # Just a small delay to prevent CPU overload
            time.sleep(0.1)
                
    except Exception as e:
        print(f"❌ Critical detection error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        print("🔄 Cleaning up camera...")
        if cap:
            cap.release()

def simulate_detection():
    """Simulate human detection for testing when no camera"""
    global human_detected, human_location, total_human_count
    
    print("🤖 Simulating human detection every 15 seconds...")
    
    while True:
        time.sleep(15)
        
        # Simulate a human detection (with GPS safety check)
        try:
            current_pos = vehicle.location.global_relative_frame
            if current_pos.lat is None or current_pos.lon is None:
                print("🤖 GPS not ready for simulation, waiting...")
                continue
            simulated_gps = create_waypoint_from_distance_bearing(current_pos, 10, 0, current_pos.alt or 10)
        except Exception as e:
            print(f"🤖 GPS error in simulation: {e}")
            continue
        
        with detection_lock:
            total_human_count += 1
            human_detected = True
            human_location = {
                'id': total_human_count,
                'gps': simulated_gps,
                'distance': 10,
                'bearing': 0,
                'confidence': 0.85
            }
        
        print(f"🤖 SIMULATED: Human detected! ID: {total_human_count}")
        
        # Keep detection active for 2 seconds
        time.sleep(2)
        
        with detection_lock:
            human_detected = False
            human_location = None

def estimate_human_distance(pixel_height, drone_altitude):
    """Estimate distance to human based on pixel height"""
    if pixel_height > 0:
        # Rough estimation: assumes 1.7m average human height
        distance = (1.7 * 500) / pixel_height  # 500 is approximate focal length
        return max(5, min(distance, 50))  # Clamp between 5-50m
    return 20

def estimate_human_bearing(x1, x2, frame_width):
    """Estimate bearing to human based on position in frame"""
    center_x = (x1 + x2) / 2
    offset_from_center = center_x - (frame_width / 2)
    # Assume 60° field of view
    bearing_offset = (offset_from_center / frame_width) * 60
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
    
    print("🎯 Mission monitor started")
    
    while True:
        try:
            # Check if we're in AUTO mode (mission mode)
            if vehicle.mode.name == "AUTO":
                
                # Check for human detection
                with detection_lock:
                    if human_detected and human_location and not mission_paused:
                        human = human_location
                        print(f"\n🚨 HUMAN DETECTED DURING MISSION!")
                        print(f"   Human ID: {human['id']}")
                        print(f"   Distance: {human['distance']:.1f}m")
                        print(f"   Confidence: {human['confidence']:.2f}")
                        
                        # Pause mission by switching to GUIDED mode
                        print("⏸️  Pausing mission to investigate human...")
                        mission_paused = True
                        vehicle.mode = VehicleMode("GUIDED")
                        
                        # Wait for mode change
                        while vehicle.mode.name != "GUIDED":
                            time.sleep(0.1)
                        
                        # Fly to human location
                        print(f"🚁 Flying to human location...")
                        vehicle.simple_goto(human['gps'])
                        
                        # Wait until close to human
                        while True:
                            current_dist = get_distance_metres(
                                vehicle.location.global_relative_frame, 
                                human['gps']
                            )
                            print(f"   Distance to human: {current_dist:.1f}m")
                            if current_dist < 3.0:  # Within 3 meters
                                break
                            time.sleep(1)
                        
                        # Hover for 5 seconds
                        print(f"🔍 Hovering near human ID {human['id']} for 5 seconds...")
                        hover_start = time.time()
                        while time.time() - hover_start < 5:
                            remaining = 5 - (time.time() - hover_start)
                            print(f"   Investigating human... {remaining:.1f}s remaining")
                            time.sleep(0.5)
                        
                        # Resume mission
                        print("✅ Investigation complete. Resuming QGC mission...")
                        vehicle.mode = VehicleMode("AUTO")
                        mission_paused = False
                        
                        # Clear detection to avoid repeated triggers
                        human_detected = False
                        human_location = None
                        
                        time.sleep(2)  # Brief pause before continuing monitoring
            
            time.sleep(0.5)  # Check every 0.5 seconds
            
        except Exception as e:
            print(f"❌ Mission monitor error: {e}")
            time.sleep(1)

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
print("🎮 QGC MISSION + HUMAN DETECTION READY")
print("="*60)
print("📱 QGroundControl Setup:")
print("   1. Open QGroundControl")
print("   2. Connect to tcp://127.0.0.1:14550")
print("   3. Plan your mission using QGC")
print("   4. Upload mission to vehicle")
print("   5. Switch to AUTO mode to start mission")
print("")
print("🎯 Human Detection:")
print("   • Camera running in background (no display window)")
print("   • All detections logged to console")
print("   • When human detected, mission pauses automatically")
print("   • Drone investigates for 5 seconds")
print("   • Mission automatically resumes")
print("")
print("⌨️  Controls:")
print("   • Press Ctrl+C to stop everything")
print("="*60)

try:
    while True:
        # Display status every 10 seconds
        print(f"\n📊 Status Update:")
        print(f"   Mode: {vehicle.mode.name}")
        print(f"   Armed: {vehicle.armed}")
        print(f"   Mission Paused: {mission_paused}")
        print(f"   Humans Detected: {total_human_count}")
        
        # Safe altitude display with null check
        try:
            altitude = vehicle.location.global_relative_frame.alt
            if altitude is not None:
                print(f"   Altitude: {altitude:.1f}m")
            else:
                print(f"   Altitude: GPS not ready")
        except:
            print(f"   Altitude: GPS not available")
        
        # Safe GPS position display
        try:
            gps_loc = vehicle.location.global_relative_frame
            if gps_loc.lat is not None and gps_loc.lon is not None:
                print(f"   Position: lat={gps_loc.lat:.6f}, lon={gps_loc.lon:.6f}")
            else:
                print(f"   Position: GPS not ready")
        except:
            print(f"   Position: GPS not available")
        
        time.sleep(10)
        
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
