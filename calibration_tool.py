import cv2
import numpy as np
import argparse
import os
import json

def load_config(path):
    if os.path.exists(path):
        with open(path, 'r') as f:
            return json.load(f)
    return {}

def save_config_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(data, f, indent=4)

# Global states
mode = 'normal' # 'normal', 'poly', 'detect_poly', 'direction'
red_roi = []
yellow_roi = []
green_roi = []
red_zone = []
detection_zone = []
allowed_dir = []
temp_dir_pts = [] # For drawing arrow

def mouse_callback(event, x, y, flags, param):
    global red_zone, detection_zone, temp_dir_pts, allowed_dir, mode
    if event == cv2.EVENT_LBUTTONDOWN:
        if mode == 'poly':
            red_zone.append([x, y])
        elif mode == 'detect_poly':
            detection_zone.append([x, y])
        elif mode == 'direction':
            temp_dir_pts.append([x, y])
            if len(temp_dir_pts) == 2:
                # Calculate vector
                p1, p2 = temp_dir_pts[0], temp_dir_pts[1]
                dx = float(p2[0] - p1[0])
                dy = float(p2[1] - p1[1])
                norm = np.sqrt(dx**2 + dy**2)
                if norm > 0:
                    allowed_dir = [dx/norm, dy/norm]
                else:
                    allowed_dir = [0.0, 0.0]
                temp_dir_pts = [] # reset
                mode = 'normal' # Auto exit mode

def draw_state(img):
    out = img.copy()
    
    # Draw ROIs
    if red_roi and len(red_roi) == 4:
        x, y, w, h = red_roi
        cv2.rectangle(out, (x, y), (x+w, y+h), (0, 0, 255), 2)
        cv2.putText(out, 'RED', (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    if yellow_roi and len(yellow_roi) == 4:
        x, y, w, h = yellow_roi
        cv2.rectangle(out, (x, y), (x+w, y+h), (0, 255, 255), 2)
        cv2.putText(out, 'YELLOW', (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    if green_roi and len(green_roi) == 4:
        x, y, w, h = green_roi
        cv2.rectangle(out, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(out, 'GREEN', (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
    # Draw Stop zone (Red Polygon)
    if len(red_zone) > 0:
        pts = np.array(red_zone, np.int32).reshape((-1, 1, 2))
        cv2.polylines(out, [pts], True, (0, 0, 255), 2)
        for pt in red_zone:
            cv2.circle(out, tuple(pt), 4, (0, 255, 255), -1)
            
    # Draw Detection zone (Blue Polygon)
    if len(detection_zone) > 0:
        pts = np.array(detection_zone, np.int32).reshape((-1, 1, 2))
        cv2.polylines(out, [pts], True, (255, 0, 0), 2)
        for pt in detection_zone:
            cv2.circle(out, tuple(pt), 4, (255, 255, 0), -1)

    # Draw Allowed Direction arrow
    if len(temp_dir_pts) == 1:
        cv2.circle(out, tuple(temp_dir_pts[0]), 4, (0, 255, 0), -1)
    elif len(allowed_dir) == 2:
        dx, dy = allowed_dir
        start_pt = (50, 150)
        end_pt = (int(50 + dx * 50), int(150 + dy * 50))
        cv2.arrowedLine(out, start_pt, end_pt, (0, 255, 0), 3, tipLength=0.3)
        cv2.putText(out, "ALLOWED DIR", (50, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
    # Draw instructions
    cv2.putText(out, "KEYS:", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(out, "1,2,3: Select Light ROIs | Z: Stop Zone | D: Detect Zone", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(out, "W: Draw Valid Direction (Click start & end point)", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(out, "U: Undo Point | N/B: Next/Prev Frm | S: Save | Q: Quit", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(out, f"Mode: {mode.upper()}", (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    
    return out

def main():
    global red_roi, yellow_roi, green_roi, red_zone, detection_zone, allowed_dir, temp_dir_pts, mode
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", type=str, default="red_light", help="Name of the scenario json")
    parser.add_argument("--video", type=str, default="data/input_01_DenDo.mp4", help="Path to video file")
    args = parser.parse_args()

    config_path = f"configs/{args.scenario}.json"
    cfg = load_config(config_path)
    
    red_roi = cfg.get("RED_LIGHT_ROI", [])
    yellow_roi = cfg.get("YELLOW_LIGHT_ROI", [])
    green_roi = cfg.get("GREEN_LIGHT_ROI", [])
    red_zone = cfg.get("RED_LIGHT_ZONE", [])
    detection_zone = cfg.get("DETECTION_ZONE", [])
    allowed_dir = cfg.get("ALLOWED_DIRECTION", [])

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"Error opening video {args.video}")
        return

    cv2.namedWindow('Calibration')
    cv2.setMouseCallback('Calibration', mouse_callback)
    
    frame_idx = 0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    while True:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            print("End of video or read error. Returning to first frame.")
            frame_idx = 0
            continue
            
        display_frame = draw_state(frame)
        cv2.imshow('Calibration', display_frame)
        
        key = cv2.waitKey(0) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('n'):
            frame_idx = min(total_frames - 1, frame_idx + 10)
        elif key == ord('b'):
            frame_idx = max(0, frame_idx - 10)
        elif key == ord('1'):
            roi = cv2.selectROI('Calibration', frame, False)
            if roi != (0,0,0,0): red_roi = list(roi)
        elif key == ord('2'):
            roi = cv2.selectROI('Calibration', frame, False)
            if roi != (0,0,0,0): yellow_roi = list(roi)
        elif key == ord('3'):
            roi = cv2.selectROI('Calibration', frame, False)
            if roi != (0,0,0,0): green_roi = list(roi)
        elif key == ord('z'):
            mode = 'poly' if mode != 'poly' else 'normal'
        elif key == ord('d'):
            mode = 'detect_poly' if mode != 'detect_poly' else 'normal'
        elif key == ord('w'):
            mode = 'direction' if mode != 'direction' else 'normal'
            temp_dir_pts = []
        elif key == ord('u'):
            if mode == 'poly' and red_zone:
                red_zone.pop()
            elif mode == 'detect_poly' and detection_zone:
                detection_zone.pop()
            elif mode == 'direction' and temp_dir_pts:
                temp_dir_pts.pop()
        elif key == ord('s'):
            new_cfg = {
                "VIDEO_PATH": args.video,
                "RED_LIGHT_ROI": red_roi,
                "YELLOW_LIGHT_ROI": yellow_roi,
                "GREEN_LIGHT_ROI": green_roi,
                "RED_LIGHT_ZONE": red_zone,
                "DETECTION_ZONE": detection_zone,
                "ALLOWED_DIRECTION": allowed_dir
            }
            save_config_json(config_path, new_cfg)
            print(f"[{args.scenario}] Configuration saved to {config_path}!")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
