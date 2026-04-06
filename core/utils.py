import cv2
import numpy as np
import json
import os

def load_config(path):
    if os.path.exists(path):
        with open(path, 'r') as f:
            return json.load(f)
    return {}

def save_config(path, data):
    with open(path, 'w') as f:
        json.dump(data, f, indent=4)

def get_brightness(frame, roi):
    if not roi or len(roi) != 4:
        return 0
    x, y, w, h = [int(v) for v in roi]
    x, y = max(0, x), max(0, y)
    w = min(w, frame.shape[1] - x)
    h = min(h, frame.shape[0] - y)
    
    if w <= 0 or h <= 0:
        return 0
        
    roi_crop = frame[y:y+h, x:x+w]
    hsv = cv2.cvtColor(roi_crop, cv2.COLOR_BGR2HSV)
    return np.mean(hsv[:, :, 2])

def get_traffic_light_state(frame, config):
    red_val = get_brightness(frame, config.get("RED_LIGHT_ROI", []))
    yellow_val = get_brightness(frame, config.get("YELLOW_LIGHT_ROI", []))
    green_val = get_brightness(frame, config.get("GREEN_LIGHT_ROI", []))
    
    states = {"RED": red_val, "YELLOW": yellow_val, "GREEN": green_val}
    max_state = max(states, key=states.get)
    max_val = states[max_state]
    
    if max_val < 50: 
        return "UNKNOWN"
    return max_state

def draw_hud(frame, config, light_state, mode_scenario="red_light"):
    # Draw ROIs if exist
    for roi, name, color in [
        (config.get("RED_LIGHT_ROI", []), 'R', (0, 0, 255)),
        (config.get("YELLOW_LIGHT_ROI", []), 'Y', (0, 255, 255)),
        (config.get("GREEN_LIGHT_ROI", []), 'G', (0, 255, 0))
    ]:
        if roi and len(roi) == 4:
            x, y, w, h = [int(v) for v in roi]
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, name, (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    # Draw Stop zone
    red_zone = config.get("RED_LIGHT_ZONE", [])
    if red_zone and len(red_zone) > 0:
        pts = np.array(red_zone, np.int32).reshape((-1, 1, 2))
        cv2.polylines(frame, [pts], True, (0, 0, 255), 2)
        # Add slight overlay
        overlay = frame.copy()
        cv2.fillPoly(overlay, [pts], (0, 0, 255))
        cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, frame)
        
    # Draw Detection zone
    det_zone = config.get("DETECTION_ZONE", [])
    if det_zone and len(det_zone) > 0:
        pts = np.array(det_zone, np.int32).reshape((-1, 1, 2))
        cv2.polylines(frame, [pts], True, (255, 0, 0), 2)

    # Draw Allowed Direction arrow if wrong_way scenario
    allowed_dir = config.get("ALLOWED_DIRECTION", [])
    if allowed_dir and len(allowed_dir) == 2:
        dx, dy = allowed_dir
        start_pt = (50, 150)
        end_pt = (int(50 + dx * 50), int(150 + dy * 50))
        cv2.arrowedLine(frame, start_pt, end_pt, (0, 255, 0), 3, tipLength=0.3)
        cv2.putText(frame, "VALID DIR", (50, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # State text based on scenario
    if mode_scenario == "red_light":
        color = (0, 255, 0)
        if light_state == "RED": color = (0, 0, 255)
        elif light_state == "YELLOW": color = (0, 255, 255)
        elif light_state == "UNKNOWN": color = (255, 255, 255)
        cv2.putText(frame, f"LIGHT: {light_state}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)
    else:
        cv2.putText(frame, f"SCENARIO: WRONG WAY", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 255), 3)

def draw_trajectory(frame, history):
    if len(history) > 1:
        pts = np.array(history, np.int32).reshape((-1, 1, 2))
        cv2.polylines(frame, [pts], False, (0, 255, 255), 2)
