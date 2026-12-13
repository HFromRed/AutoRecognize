"""Verify captured light patterns and export session-disjoint plate crops."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

CLASSES = ("off", "pending", "active")


def lit_mask(image):
    blue, green, red = cv2.split(image.astype(np.int16))
    return ((blue > 135) & (blue - red > 85) & (blue - green > 40)
            | (red > 155) & (red - blue > 95) & (red - green > 85)).astype(np.uint8)


def components(mask, minimum=6):
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    return [(stat, center) for stat, center in zip(stats[1:], centers[1:])
            if stat[4] >= minimum]


def square_crop(image, box):
    x, y, w, h = box
    return image[y:y+h, x:x+w]


def plate_boxes(pending):
    # The observation camera is aimed at the hub. Limit calibration to the
    # immediate vicinity of the hub so field markings cannot form candidates.
    height, width = pending.shape[:2]
    mask = lit_mask(pending)
    lights = [(stat, center) for stat, center in components(mask, 25)
              if stat[cv2.CC_STAT_AREA] < 1200 and max(stat[2:4]) < 55
              and np.linalg.norm(center - [width / 2, height / 2]) < width * .23]
    if len(lights) != 20:
        raise ValueError(f"Expected 20 individually rendered bars, found {len(lights)}")
    points = np.float32([center for _, center in lights])
    cv2.setRNGSeed(17)
    _, assignment, centers = cv2.kmeans(points, 5, None,
        (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 80, .01),
        10, cv2.KMEANS_PP_CENTERS)
    boxes = []
    for index, (x, y) in enumerate(centers):
        group = points[assignment[:, 0] == index]
        if len(group) != 4:
            raise ValueError("A plate does not have four distinct light bars")
        radius = int(np.ceil(np.max(np.linalg.norm(group - [x, y], axis=1)) * 1.65))
        boxes.append((int(x) - radius, int(y) - radius, radius * 2, radius * 2))
    return sorted(boxes)


def export(data, output, config):
    output.mkdir(parents=True, exist_ok=True)
    entries, rejected, montage, background = [], [], [], []
    seen = {}
    for session in sorted(data.glob("session-*")):
        session_id = int(session.name.split("-")[-1])
        split = ("test" if session_id in config["test_sessions"] else
                 "validation" if session_id in config["validation_sessions"] else "train")
        by_label = {row["candidate"]: row for row in map(json.loads,
                    (session / "frames.jsonl").read_text().splitlines())}
        if not all(label in by_label for label in CLASSES):
            rejected.append(dict(session=session_id, reason="incomplete capture"))
            continue
        frames = {label: cv2.imread(str(session / by_label[label]["file"])) for label in CLASSES}
        try:
            boxes = plate_boxes(frames["pending"])
        except ValueError as exc:
            rejected.append(dict(session=session_id, reason=str(exc)))
            continue
        for index, box in enumerate(((35, 35, 96, 96), (1100, 560, 96, 96))):
            name = f"{session.name}-background-{index}.png"
            if not cv2.imwrite(str(output / name), square_crop(frames["off"], box)):
                raise OSError(name)
            background.append(dict(file=name, session=session.name, split=split, box=box,
                                   source=by_label["off"]["file"]))
        for index, box in enumerate(boxes):
            crops = {label: square_crop(frame, box) for label, frame in frames.items()}
            counts = [len(components(lit_mask(crops[label]), 20)) for label in CLASSES]
            if counts != [0, 4, 2]:
                rejected.append(dict(session=session_id, roi=index, bars=counts))
                continue
            tiles = []
            for label, crop in crops.items():
                digest = hashlib.sha256(crop.tobytes()).hexdigest()
                if digest in seen and seen[digest] != split:
                    raise ValueError(f"Exact image duplicate across splits: {session.name}")
                seen[digest] = split
                name = f"{session.name}-{index}-{label}.png"
                if not cv2.imwrite(str(output / name), crop):
                    raise OSError(name)
                entries.append(dict(file=name, session=session.name, plate=index, box=box,
                                    label=label, split=split, side=by_label[label]["side"],
                                    stamp=by_label[label]["stamp"]))
                tile = cv2.resize(crop, (96, 96))
                cv2.putText(tile, label, (3, 90), cv2.FONT_HERSHEY_SIMPLEX, .38, (255,255,255), 1)
                tiles.append(tile)
            if index == 0:
                montage.append(cv2.hconcat(tiles))
    (output / "manifest.json").write_text(json.dumps(entries, indent=2))
    (output / "background.json").write_text(json.dumps(background, indent=2))
    (output / "rejected.json").write_text(json.dumps(rejected, indent=2))
    if montage:
        cv2.imwrite(str(output / "review.jpg"), cv2.vconcat(montage))
    print(Counter((entry["split"], entry["label"]) for entry in entries))
    print(f"Rejected: {rejected}")
    if set(entry["split"] for entry in entries) != {"train", "validation", "test"}:
        raise ValueError("Train, validation and test each require verified plates")


def load(path, size):
    splits = {}
    for row in json.loads((path / "manifest.json").read_text()):
        split = splits.setdefault(row["split"], ([], [], []))
        crop = cv2.imread(str(path / row["file"]))
        split[0].append(cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA))
        split[1].append(CLASSES.index(row["label"]))
        split[2].append(row)
    return {key: (np.asarray(images), np.asarray(labels), rows)
            for key, (images, labels, rows) in splits.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    args = parser.parse_args()
    export(args.data, args.output, json.loads(args.config.read_text()))
