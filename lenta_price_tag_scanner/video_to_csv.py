"""Detect and track price tags, then rank crops for OCR."""

import gc
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from .build_datasets import checksum, resolve, write_json
from .crop_quality import quality, rejection_reasons
from .detector_assets import classifier_selection, detector_for_video


def bbox_iou(left, right):
    width = max(0, min(left[2], right[2]) - max(left[0], right[0]))
    height = max(0, min(left[3], right[3]) - max(left[1], right[1]))
    intersection = width * height
    left_area = max(0, left[2] - left[0]) * max(0, left[3] - left[1])
    right_area = max(0, right[2] - right[0]) * max(0, right[3] - right[1])
    return intersection / max(1, left_area + right_area - intersection)


def select_crops(cfg, output):
    import cv2
    import torch
    from ultralytics import YOLO

    classifier, transform = None, None
    efficient_mode = cfg.get("efficient_mode", "filter" if cfg.efficient_weights else "off")
    if cfg.efficient_weights and efficient_mode != "off":
        from .classifier import load_classifier

        classifier, transform, _ = load_classifier(resolve(cfg.efficient_weights))
    videos = sorted(resolve(cfg.videos).glob(cfg.pattern))
    if not videos:
        raise ValueError("Local videos not found")
    detectors = {video.name: detector_for_video(cfg, video) for video in videos}
    write_json(output / "detectors.json", detectors)
    all_tracks = []
    counts = Counter()
    with (output / "filter_audit.jsonl").open("w", encoding="utf-8") as audit:
        for video in videos:
            detector = YOLO(detectors[video.name]["checkpoint"])  # Reset tracker per video.
            capture = cv2.VideoCapture(str(video))
            fps = capture.get(cv2.CAP_PROP_FPS)
            if not capture.isOpened() or not math.isfinite(fps) or fps <= 0:
                raise ValueError(f"Cannot decode video: {video}")
            candidates, observed = defaultdict(list), set()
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
                        crop = Image.fromarray(cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB))
                        values = quality(crop, cfg.quality)
                        reasons = rejection_reasons(values, cfg.quality)
                        classifier_score = None
                        if classifier is not None and not reasons:
                            with torch.inference_mode():
                                classifier_score = float(
                                    torch.sigmoid(classifier(transform(crop).unsqueeze(0))).item()
                                )
                        base_rank = math.log1p(values["sharpness"]) * math.sqrt(values["min_side"])
                        rank, classifier_rejected = classifier_selection(
                            base_rank,
                            classifier_score,
                            efficient_mode,
                            cfg.efficient_threshold,
                            cfg.get("efficient_rank_weight", 0.5),
                        )
                        if classifier_rejected:
                            reasons.append("efficientnet")
                        record = dict(
                            filename=video.name,
                            track_id=track,
                            tracker_id=tracker_id,
                            frame_index=frame_index,
                            frame_timestamp=timestamp,
                            timestamp_source="decoder_pts",
                            bbox_xyxy=[x1, y1, x2, y2],
                            quality=values,
                            detector_score=float(box.conf.item()),
                            rejected=reasons,
                            classifier_score=classifier_score,
                            efficient_mode=efficient_mode,
                        )
                        audit.write(json.dumps(record) + "\n")
                        if reasons:
                            counts["rejected_crops"] += 1
                            for reason in reasons:
                                counts["reject_" + reason] += 1
                            continue
                        counts["accepted_crops"] += 1
                        record["rank"] = rank
                        # Store only top K crops, not every frame of a track.
                        entries = candidates[track]
                        if len(entries) >= cfg.top_k and rank <= entries[-1][0]["rank"]:
                            continue
                        entries.append((record, crop))
                        entries.sort(key=lambda item: item[0]["rank"], reverse=True)
                        del entries[cfg.top_k :]
                for track in sorted(observed):
                    selected = []
                    for slot, (record, crop) in enumerate(candidates[track]):
                        relative = Path("crops") / video.stem / f"track_{track:06d}_{slot}.png"
                        path = output / relative
                        path.parent.mkdir(parents=True, exist_ok=True)
                        crop.save(path)
                        record["image"] = relative.as_posix()
                        record["sha256"] = checksum(path)
                        selected.append(record)
                    all_tracks.append(dict(filename=video.name, track_id=track, crops=selected))
                counts["tracks"] += len(observed)
                counts["tracks_without_usable_crop"] += sum(
                    not candidates[track_key] for track_key in observed
                )
                print(f"Detection complete: {video.name}, {len(observed)} tracks", flush=True)
            finally:
                capture.release()
            del detector
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    write_json(output / "tracks.json", all_tracks)
    write_json(output / "detection_summary.json", dict(counts))
    with (output / "ocr_inputs.jsonl").open("w", encoding="utf-8") as stream:
        for track in all_tracks:
            for crop in track["crops"]:
                stream.write(json.dumps(crop) + "\n")
    return all_tracks, counts
