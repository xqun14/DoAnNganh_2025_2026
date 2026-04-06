import cv2
import argparse
import time
import json
import os
import numpy as np
from datetime import datetime

from core.tracker import VehicleTracker
from core.trajectory import TrajectoryManager
from core.violation import ViolationDetector
from core.utils import load_config, get_traffic_light_state, draw_hud, draw_trajectory

def save_log(logs, output_path="logs.json"):
    with open(output_path, "w") as f:
        json.dump(logs, f, indent=4)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", type=str, default="red_light", help="Scenario to run: red_light or wrong_way")
    parser.add_argument("--config", type=str, default=None, help="Force override config path")
    args = parser.parse_args()

    config_path = args.config if args.config else f"configs/{args.scenario}.json"
    if not os.path.exists(config_path):
        print(f"Error: Config file {config_path} not found. Đang khởi tạo file rỗng...")
        # Tạo file trống để module không bị crash nếu chạy lần đầu
        from core.utils import save_config as _sc
        _sc(config_path, {})
    
    config = load_config(config_path)
    # Default fallback to original video path from config or user's standard if not set
    video_path = config.get("VIDEO_PATH", "data/input_01_DenDo.mp4")
    
    tracker = VehicleTracker()
    traj_manager = TrajectoryManager(max_history=50, direction_frames=20)
    detector = ViolationDetector(config)
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error opening video {video_path}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0: fps = 25
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_video_path = f"output_{args.scenario}.mp4"
    out = cv2.VideoWriter(out_video_path, fourcc, fps, (width, height))

    violating_ids = set()
    logs = []
    
    detection_polygon = None
    if config.get("DETECTION_ZONE", []):
        detection_polygon = np.array(config.get("DETECTION_ZONE"), np.int32)

    print(f"--- MODE: {args.scenario.upper()} ---")
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1
        
        light_state = "UNKNOWN"
        if args.scenario == "red_light":
            light_state = get_traffic_light_state(frame, config)

        results = tracker.track(frame)
        active_ids = set()
        
        if results.boxes is not None and results.boxes.id is not None:
            boxes = results.boxes.xyxy.cpu().numpy()
            track_ids = results.boxes.id.cpu().numpy().astype(int)
            class_ids = results.boxes.cls.cpu().numpy().astype(int)
            classes_names = results.names
            
            for box, track_id, class_id in zip(boxes, track_ids, class_ids):
                x1, y1, x2, y2 = map(int, box)
                cx = int((x1 + x2) / 2)
                cy = y2  # Bottom-center
                
                active_ids.add(track_id)
                traj_manager.update(track_id, cx, cy)
                
                # Filter by Detection Zone
                if detection_polygon is not None:
                    if cv2.pointPolygonTest(detection_polygon, (float(cx), float(cy)), False) < 0:
                        continue
                        
                # Check Violations
                is_violating = track_id in violating_ids
                
                if not is_violating:
                    if args.scenario == "red_light":
                        if detector.check_red_light(cx, cy, light_state):
                            is_violating = True
                            violation_type = "RED_LIGHT"
                    elif args.scenario == "wrong_way":
                        direction = traj_manager.get_direction(track_id)
                        if detector.check_wrong_way(direction):
                            is_violating = True
                            violation_type = "WRONG_WAY"

                    if is_violating:
                        violating_ids.add(track_id)
                        v_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        print(f"[{violation_type}] Frame {frame_count}: Vehicle ID {track_id} (Class: {classes_names[class_id]})!")
                        
                        # Store clean dictionary without numpy arrays for json dump
                        dir_tuple = traj_manager.get_direction(track_id)
                        logs.append({
                            "id": int(track_id),
                            "class": classes_names[class_id],
                            "violation": violation_type,
                            "time": v_time,
                            "frame": frame_count,
                            "direction": [float(dir_tuple[0]), float(dir_tuple[1])]
                        })

                # UI Drawing for Vehicles in Zone
                box_color = (0, 0, 255) if is_violating else (255, 0, 0) # Red for violation, Blue/Green otherwise
                label = f"ID:{track_id} {'⛔ WRONG WAY' if is_violating and args.scenario=='wrong_way' else '🔴' if is_violating else ''}"
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
                cv2.circle(frame, (cx, cy), 4, box_color, -1)
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_color, 2)
                
                # Draw Trajectory Line (History path)
                draw_trajectory(frame, traj_manager.get_trajectory(track_id))

        traj_manager.clean_stale(active_ids)
        draw_hud(frame, config, light_state, mode_scenario=args.scenario)
        
        cv2.imshow("Violation System", frame)
        out.write(frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    save_log(logs, f"logs_{args.scenario}.json")
    print(f"\n[DONE] Processing complete.")
    print(f"- Video Extract: {out_video_path}")
    print(f"- Violations Log: logs_{args.scenario}.json")

if __name__ == "__main__":
    main()
