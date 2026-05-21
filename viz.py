"""Drawing functions for detections and lane data on video frames."""

import cv2

CLASS_COLORS = {
    0: (255, 100, 100),    # person — light blue
    1: (100, 255, 255),    # bicycle — yellow
    2: (0, 255, 0),        # car — green
    3: (100, 255, 100),    # motorcycle — light green
    5: (0, 200, 255),      # bus — orange
    7: (0, 150, 255),      # truck — darker orange
    9: (0, 0, 255),        # traffic light — red
    11: (0, 0, 200),       # stop sign — dark red
}

DEFAULT_COLOR = (200, 200, 200)

def draw_detections(frame, detections, thickness=2):
    for det in detections:
        x1, y1, x2, y2 = det["xyxy"]
        color = CLASS_COLORS.get(det["cls_id"], DEFAULT_COLOR)
        label = f"{det['cls_name']} {det['conf']:.0%}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        (text_w, text_h), _ = cv2.getTextSize(
            label, 
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
        )
        cv2.rectangle(frame, (x1 ,y1 - text_h -6),
                      (x1 + text_w + 4, y1), color, -1)
        
        cv2.putText(frame, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        
    return frame

def draw_hud(frame, lines, origin=(10, 10), line_height=24):
    x, y= origin
    for i, line in enumerate(lines):
        text_y = y + (i + 1) * line_height

        cv2.putText(frame,
                    line,
                    (x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2)
    return frame 