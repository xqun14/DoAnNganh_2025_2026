import cv2
import numpy as np

class ViolationDetector:
    def __init__(self, config):
        self.config = config
        self.red_zone = np.array(config.get("RED_LIGHT_ZONE", []), np.int32)
        
        allowed = config.get("ALLOWED_DIRECTION")
        if allowed and len(allowed) == 2:
            dx, dy = allowed
            norm = np.sqrt(dx**2 + dy**2)
            if norm > 1e-6:
                self.allowed_dir = (dx/norm, dy/norm)
            else:
                self.allowed_dir = None
        else:
            self.allowed_dir = None

    def check_red_light(self, cx, cy, light_state):
        if light_state != "RED": return False
        if len(self.red_zone) < 3: return False
        
        dist = cv2.pointPolygonTest(self.red_zone, (float(cx), float(cy)), False)
        return dist >= 0

    def check_wrong_way(self, direction_vector):
        if not self.allowed_dir:
            return False
            
        vx, vy = direction_vector
        if vx == 0 and vy == 0:
            return False
            
        # Dot product = cos(theta) because allowed_dir is normalized 
        # and direction_vector should be normalized
        cos_theta = (vx * self.allowed_dir[0]) + (vy * self.allowed_dir[1])
        
        # Stricter backward detection (angle > ~107 deg)
        return cos_theta < -0.3
