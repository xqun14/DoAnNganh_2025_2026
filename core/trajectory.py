import numpy as np
import collections

class TrajectoryManager:
    def __init__(self, max_history=30, direction_frames=10):
        # track_id -> deque of (cx, cy)
        self.histories = collections.defaultdict(lambda: collections.deque(maxlen=max_history))
        self.direction_frames = direction_frames

    def update(self, track_id, cx, cy):
        self.histories[track_id].append((cx, cy))

    def get_trajectory(self, track_id):
        return list(self.histories[track_id])

    def get_direction(self, track_id):
        """
        Calculate normalized direction vector based on the history.
        Uses point at current t and point at t - direction_frames.
        Returns (dx, dy) or (0, 0) if history too short.
        """
        history = self.histories[track_id]
        
        # Bắt buộc phải có đủ lịch sử (ví dụ >= 10 frames)
        # để chắc chắn xe đang di chuyển mượt mà, tránh box mới khởi tạo bị giật ngược.
        if len(history) < 10:
            return (0.0, 0.0)
            
        # Compare current point with a past point up to `direction_frames` ago
        idx_past = max(0, len(history) - self.direction_frames - 1)
        p_current = history[-1]
        p_past = history[idx_past]

        dx = p_current[0] - p_past[0]
        dy = p_current[1] - p_past[1]
        
        norm = np.sqrt(dx**2 + dy**2)
        
        # Yếu tố cực kỳ quan trọng: Lọc nhiễu Box Jitter
        # Nếu box xe chỉ nhúc nhích < 25 pixel do nhiễu detection 
        # (nhưng vô tình lùi lại 1 pixel), bỏ qua không tính toán vector chuyển động.
        if norm < 25.0:
            return (0.0, 0.0)
            
        return (dx/norm, dy/norm)

    def clean_stale(self, active_track_ids):
        """Remove trajectories of IDs that are no longer active to prevent memory leak."""
        stale_ids = [tid for tid in self.histories.keys() if tid not in active_track_ids]
        for tid in stale_ids:
            del self.histories[tid]
