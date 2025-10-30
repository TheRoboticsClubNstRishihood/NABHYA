# Autonomous Drone Mission System with Human Detection

## Overview

This project creates an autonomous drone system that integrates QGroundControl mission planning with real-time human detection using YOLO computer vision. The drone executes pre-planned missions but automatically pauses to investigate detected humans, then resumes the mission.

**Key Features:**
- QGroundControl mission planning and execution
- Real-time human detection using YOLOv8
- Automatic mission interruption for human investigation
- Seamless mission resumption after investigation
- SITL simulation for safe testing

**Target Users:** Developers, drone enthusiasts, researchers, students

## System Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│  QGroundControl │───▶│    MAVProxy     │───▶│   ArduPilot     │
│ Mission Planning│    │ Communication   │    │   SITL Drone    │
└─────────────────┘    │     Bridge      │    └─────────────────┘
                       └─────────────────┘             │
                              ▲                        │
                              │                        ▼
                       ┌─────────────────┐    ┌─────────────────┐
                       │   DroneKit      │◀───│ Human Detection │
                       │ Python Control  │    │   YOLO Thread   │
                       └─────────────────┘    └─────────────────┘
                              ▲
                              │
                       ┌─────────────────┐
                       │ Mission Monitor │
                       │   Thread        │
                       └─────────────────┘
```

**Core Components:**
- **ArduPilot SITL**: Drone simulation environment
- **MAVProxy**: Communication bridge between components
- **QGroundControl**: Mission planning interface
- **YOLO Detection**: Real-time human detection thread
- **Mission Monitor**: Oversees mission execution and interruptions
- **DroneKit**: Python control interface

## Requirements

### System Requirements
- **OS**: macOS 12+ or Ubuntu 20.04+
- **Python**: 3.11 (not 3.13)
- **RAM**: 8GB minimum
- **Camera**: USB webcam (optional - simulation mode available)

### Dependencies
- `dronekit` - Drone control
- `ultralytics` - YOLO computer vision
- `opencv-python` - Computer vision processing
- `numpy` - Numerical computations
- `mavproxy` - MAVLink communication
- `ArduPilot` - SITL simulation
- `QGroundControl` - Mission planning

## Installation

### 1. Setup Environment
```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install dronekit dronekit-sitl mavproxy ultralytics opencv-python numpy
```

### 2. Install ArduPilot SITL
```bash
git clone https://github.com/ArduPilot/ardupilot.git
cd ardupilot
git submodule update --init --recursive
./waf configure --board sitl
./waf copter
```

### 3. Install QGroundControl
Download from https://qgroundcontrol.com/

## Usage

### Quick Start
1. **Launch System:**
   ```bash
   python3 human_detection_mission.py
   ```

2. **Setup QGroundControl:**
   - Open QGroundControl
   - Connect to `tcp://127.0.0.1:14550`
   - Plan mission with waypoints
   - Upload mission to vehicle

3. **Execute Mission:**
   - Switch vehicle to AUTO mode
   - System automatically detects humans and investigates

### How It Works

1. **Mission Execution**: Drone follows QGC waypoints in AUTO mode
2. **Human Detection**: Background YOLO processing scans for humans
3. **Automatic Response**: When human detected:
   - Switches to GUIDED mode
   - Flies to estimated human location
   - Hovers for 5 seconds
   - Returns to AUTO mode to resume mission

### Status Monitoring
- Console displays real-time status every 10 seconds
- Shows mode, armed status, detection count, GPS position
- Logs all detection and mission events

## Configuration

### Detection Settings
- **Confidence Threshold**: 0.3 (configurable)
- **Investigation Distance**: 5-50m estimation
- **Hover Duration**: 5 seconds
- **Camera Field of View**: 60° assumed

### System Parameters
- **Update Frequency**: Status every 10 seconds
- **Detection Frequency**: Continuous processing
- **GPS Safety**: Automatic null checks

## Troubleshooting

### Common Issues

| Issue | Symptom | Solution |
|-------|---------|----------|
| SITL Won't Start | No "SITL started" message | Check ArduPilot build path, rebuild if needed |
| QGC No Connection | No telemetry in QGC | Verify MAVProxy running on port 14550 |
| No Camera | "No camera found" message | System uses simulation mode automatically |
| No Detection | Missions run without interruption | Check camera permissions, verify YOLO model |
| Won't Resume | Stuck in GUIDED mode | Check GPS lock, restart system if needed |

### Debug Commands
```bash
# Test SITL independently
./ardupilot/build/sitl/bin/arducopter --model quad --speedup 1 --serial0 tcp:127.0.0.1:5760

# Test MAVProxy
mavproxy.py --master=tcp:127.0.0.1:5760 --out=127.0.0.1:14550

# Test YOLO
python3 -c "from ultralytics import YOLO; YOLO('yolov8m.pt')"
```

## Limitations

### Current Constraints
- **Platform**: SITL simulation only (no physical hardware)
- **OS Support**: macOS/Linux (Windows untested)
- **Detection Range**: Limited by camera field of view
- **GPS Accuracy**: Estimation-based positioning
- **Processing**: Requires capable hardware for real-time YOLO

### Known Issues
- Camera compatibility varies by system
- GPS estimation is approximate
- Thread synchronization requires careful testing
- Performance depends on hardware capabilities



## Contributing

### Development Setup
1. Fork repository
2. Create feature branch
3. Test in SITL simulation
4. Submit pull request

### Code Standards
- PEP 8 Python style
- Comprehensive error handling
- Thread-safe operations
- Clear documentation

## License

Open-source project. Ensure compliance with local drone regulations.

---

**Version**: 1.0
**Last Updated**: October 30, 2025
**Repository**: [Project URL]
