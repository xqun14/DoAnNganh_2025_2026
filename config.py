# Configuration for Red Light Violation Detection System

# Stop zone (Polygon coordinates)
RED_LIGHT_ZONE = [[271, 894], [665, 741], [923, 923], [280, 926]]

# General Vehicle Detection Zone (Polygon coordinates)
DETECTION_ZONE = [[111, 360], [344, 245], [624, 443], [973, 660], [1086, 702], [1177, 726], [1176, 923], [717, 922], [278, 921], [180, 627]]

# Traffic light ROIs [x, y, w, h]
RED_LIGHT_ROI = [1003, 164, 26, 32]
YELLOW_LIGHT_ROI = [1002, 210, 26, 27]
GREEN_LIGHT_ROI = [1002, 250, 25, 28]

# Video input path
VIDEO_PATH = 'data/input_01_DenDo.mp4'

# Output settings
OUTPUT_VIDEO_PATH = 'output.mp4'
