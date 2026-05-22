"""ADAS detection pipeline"""

import argparse
import time
import cv2

from detector import Detector
from lane_detector import LaneDetector
from viz import draw_detections, draw_hud, TrailManager, draw_trails


def process_video(input_path, output_path, model_name="yolov8l.pt",
                  conf_threshold=0.4, use_tracking=True, 
                  use_lanes=True, show_preview=False):
    detector = Detector(model_name=model_name, 
                        conf_threshold=conf_threshold,
                        use_tracking=use_tracking,)

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"Error: could not open {input_path}")
        return
    lane = LaneDetector() if use_lanes else None
    trails = TrailManager(max_length=30) if use_tracking else None
    
    fps_in = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Input: {width}x{height} @ {fps_in:.1f} fps, {total} frames")

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps_in, (width, height))

    # Warmup
    ret, warmup = cap.read()
    if ret:
        detector.warmup(warmup)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    frame_count = 0
    start = time.time()
    running_fps = 0.0
    lane_status = "—"

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        #lane detection
        if lane is not None:
            lane_result = lane.detect(frame)
            frame = lane_result.draw_on(frame)
            lane_status = "both" if lane_result.has_both_lanes else "partial"
        else:
            lane_result = None
        
        #object detection
        detections = detector.detect(frame)
        if trails is not None:
            trails.update(detections)
            draw_trails(frame, trails)
        draw_detections(frame, detections)

        # HUD
        hud_lines = [
            f"Model: {model_name}",
            f"FPS: {running_fps:.1f}",
            f"Detections: {len(detections)}",
        ]
        draw_hud(frame, hud_lines)

        out.write(frame)

        if show_preview:
            preview = cv2.resize(frame, None, fx=0.6, fy=0.6)
            cv2.imshow("ADAS Detection (q to abort)", preview)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        frame_count += 1
        if frame_count % 30 == 0:
            elapsed = time.time() - start
            running_fps = frame_count / elapsed
            print(f"Processed {frame_count}/{total} | "
                  f"running fps: {running_fps:.1f}")

    elapsed = time.time() - start
    avg_fps = frame_count / max(elapsed, 1e-6)

    cap.release()
    out.release()
    if show_preview:
        cv2.destroyAllWindows()

    print(f"\n=== Done ===")
    print(f"Frames: {frame_count}")
    print(f"Time:   {elapsed:.1f}s")
    print(f"FPS:    {avg_fps:.1f}")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ADAS object detection on video")
    parser.add_argument("input", help="Path to input video")
    parser.add_argument("output", help="Path to output video")
    parser.add_argument("--model", default="yolov8l.pt")
    parser.add_argument("--conf", type=float, default=0.4)
    parser.add_argument("--no-tracking", action="store_true")
    parser.add_argument("--no-lanes", action="store_true")
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()

    process_video(
        args.input, args.output,
        model_name=args.model,
        conf_threshold=args.conf,
        use_tracking=not args.no_tracking,
        show_preview=args.preview,
    )