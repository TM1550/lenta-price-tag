"""Detect and track price tags in video."""

import math
from collections import Counter

from .build_datasets import resolve, write_json
from .detector_assets import detector_for_video


def bbox_iou(left, right):
    width = max(0, min(left[2], right[2]) - max(left[0], right[0]))
    height = max(0, min(left[3], right[3]) - max(left[1], right[1]))
    intersection = width * height
    left_area = max(0, left[2] - left[0]) * max(0, left[3] - left[1])
    right_area = max(0, right[2] - right[0]) * max(0, right[3] - right[1])
    return intersection / max(1, left_area + right_area - intersection)


def track_detections(cfg, output):
    import cv2
    from ultralytics import YOLO

    videos = sorted(resolve(cfg.videos).glob(cfg.pattern))
    if not videos:
        raise ValueError("Local videos not found")
    detectors = {video.name: detector_for_video(cfg, video) for video in videos}
    write_json(output / "detectors.json", detectors)
    all_tracks = []
    counts = Counter()
    for video in videos:
        detector = YOLO(detectors[video.name]["checkpoint"])  # Reset tracker per video.
        capture = cv2.VideoCapture(str(video))
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Cannot decode video: {video}")
        observed = set()
        states = {}
        next_track = 0
        frame_index = -1
        previous_timestamp = -1.0
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                frame_index += 1
                if cfg.max_frames and frame_index >= cfg.max_frames:
                    break
                timestamp = float(capture.get(cv2.CAP_PROP_POS_MSEC))
                if not math.isfinite(timestamp) or timestamp <= previous_timestamp:
                    raise ValueError(
                        f"Non-increasing decoder timestamp: {video}, frame {frame_index}"
                    )
                previous_timestamp = timestamp
                if frame_index % cfg.stride:
                    continue
                counts["sampled_frames"] += 1
                prediction = detector.track(
                    frame,
                    persist=True,
                    tracker=cfg.tracker,
                    conf=cfg.detector_conf,
                    iou=cfg.get("detector_iou", 0.5),
                    imgsz=cfg.imgsz,
                    device=cfg.detector_device,
                    verbose=False,
                )[0]
                for index, box in enumerate(prediction.boxes):
                    counts["detections"] += 1
                    if box.id is None:
                        counts["unconfirmed_detections"] += 1
                        continue
                    tracker_id = int(box.id.item())
                    frame_height, frame_width = frame.shape[:2]
                    x1, y1, x2, y2 = box.xyxy[0].cpu().tolist()
                    x1, y1 = max(0, math.floor(x1)), max(0, math.floor(y1))
                    x2, y2 = min(frame_width, math.ceil(x2)), min(frame_height, math.ceil(y2))
                    if x2 <= x1 or y2 <= y1:
                        counts["invalid_bbox"] += 1
                        continue
                    bbox = [x1, y1, x2, y2]
                    previous = states.get(tracker_id)
                    if (
                        previous is None
                        or timestamp - previous["last"] > cfg.track_max_gap_ms
                        or timestamp - previous["start"] > cfg.track_max_span_ms
                        or bbox_iou(bbox, previous["bbox"]) < cfg.track_min_iou
                    ):
                        next_track += 1
                        previous = dict(track=next_track, start=timestamp)
                        counts["identity_segments"] += 1
                    previous.update(last=timestamp, bbox=bbox)
                    states[tracker_id] = previous
                    track = previous["track"]
                    observed.add(track)
                    all_tracks.append(
                        dict(
                            filename=video.name,
                            track_id=track,
                            tracker_id=tracker_id,
                            frame_index=frame_index,
                            frame_timestamp=timestamp,
                            timestamp_source="decoder_pts",
                            bbox_xyxy=bbox,
                            detector_score=float(box.conf.item()),
                        )
                    )
            counts["tracks"] += len(observed)
        finally:
            capture.release()
    write_json(output / "track_observations.json", all_tracks)
    write_json(output / "detection_summary.json", dict(counts))
    return all_tracks, counts
