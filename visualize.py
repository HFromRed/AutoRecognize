"""ROS camera or still-frame viewer. Classification consumes pixels and ROIs only."""
import argparse
from collections import deque
import json
from pathlib import Path
import time

import cv2
import numpy as np

from dataset import CLASSES, plate_boxes, square_crop
from inference import Classifier, METHODS

COLORS = ((165, 165, 165), (0, 210, 255), (95, 220, 65))


def render(frame, boxes, classifier, fps=None):
    h, w = frame.shape[:2]
    boxes = [(x, y, bw, bh) for x, y, bw, bh in boxes
             if 0 <= x < x+bw <= w and 0 <= y < y+bh <= h]
    crops = [square_crop(frame, box) for box in boxes]
    start = time.perf_counter_ns()
    indices, scores = classifier.predict(crops) if crops else ([], None)
    latency = (time.perf_counter_ns() - start) * 1e-6 if crops else None
    canvas = cv2.copyMakeBorder(frame, 46, 130, 0, 0, cv2.BORDER_CONSTANT, value=(32, 29, 27))
    fps_text = f"{fps:.1f} FPS" if fps is not None else "FPS n/a"
    delay = f"{latency:.2f} ms / {len(crops)} ROIs" if latency is not None else "Select ROIs"
    cv2.putText(canvas, f"{classifier.method.upper()}   |   {delay}   |   {fps_text}",
                (18, 30), cv2.FONT_HERSHEY_SIMPLEX, .7, (241,241,241), 1, cv2.LINE_AA)
    for i, (box, category, crop) in enumerate(zip(boxes, indices, crops)):
        x, y, bw, bh = box
        label = CLASSES[category]
        if scores is not None:
            label += f" {scores[i]:.2f}"
        y += 46
        cv2.rectangle(canvas, (x,y), (x+bw,y+bh), COLORS[category], 2)
        cv2.putText(canvas, label, (x, max(60,y-5)), cv2.FONT_HERSHEY_SIMPLEX,
                    .55, COLORS[category], 2, cv2.LINE_AA)
        left = 15 + i * 116
        if left + 82 <= w:
            canvas[h+56:h+138, left:left+82] = cv2.resize(crop, (82,82))
            cv2.putText(canvas, label, (left,h+155), cv2.FONT_HERSHEY_SIMPLEX,
                        .4, COLORS[category], 1, cv2.LINE_AA)
    cv2.putText(canvas, "1/2/3 Method   R Select ROIs   S Screenshot   Q Quit",
                (15, h+172), cv2.FONT_HERSHEY_SIMPLEX, .47, (200,200,200), 1, cv2.LINE_AA)
    return canvas, latency


def frames(topic):
    import rclpy
    from cv_bridge import CvBridge
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image

    rclpy.init()
    node = Node("vision_lab_view")
    bridge = CvBridge()
    latest = deque(maxlen=1)
    recent = deque(maxlen=60)

    def callback(msg):
        recent.append(time.perf_counter())
        latest.append(msg)

    node.create_subscription(Image, topic, callback, qos_profile_sensor_data)
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=.05)
            if latest:
                frame = bridge.imgmsg_to_cv2(latest.pop(), "bgr8")
                fps = (len(recent)-1)/(recent[-1]-recent[0]) if len(recent) >= 2 else None
                yield frame, fps
            else:
                yield None, None
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def save(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--method", choices=METHODS, default="cnn")
    parser.add_argument("--topic", default="/camera/image_raw")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--reference", type=Path, help="All-pending calibration image from same fixed view")
    parser.add_argument("--rois", type=Path, help="Load/save manually selected rectangles as JSON")
    parser.add_argument("--output", type=Path, help="Headless annotated screenshot")
    parser.add_argument("--frames", type=int, default=1, help="Live frames before headless screenshot")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.reference:
        boxes = plate_boxes(cv2.imread(str(args.reference)))
    elif args.rois and args.rois.exists():
        boxes = json.loads(args.rois.read_text())
    else:
        boxes = []
    models = {name: Classifier(name, args.weights) for name in METHODS}
    model = models[args.method]
    if args.image:
        still = cv2.imread(str(args.image))
        if still is None:
            parser.error("Cannot read input image")
        stream = ((still, None) for _ in iter(int, 1))
    else:
        stream = frames(args.topic)
    window = "RoboMiniSim light recognition"
    if not args.output:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    processed = 0
    try:
        for frame, fps in stream:
            if frame is not None:
                canvas, delay = render(frame, boxes, model, fps)
                processed += 1
                if args.output and processed >= args.frames:
                    save(args.output, canvas)
                    print(json.dumps(dict(frames=processed, fps=fps, inference_ms=delay,
                                          rois=len(boxes), method=model.method)))
                    break
                if not args.output:
                    cv2.imshow(window, canvas)
            if args.output:
                continue
            key = cv2.waitKey(1 if not args.image else 30) & 0xff
            if key in (27, ord("q")):
                break
            if key in b"123":
                model = models[METHODS[key - ord("1")]]
            if key == ord("s") and frame is not None:
                save(Path(f"vision-{time.time_ns()}.png"), canvas)
            if key == ord("r") and frame is not None:
                selected = cv2.selectROIs(window, frame, showCrosshair=True)
                if len(selected):
                    boxes = np.asarray(selected).tolist()
                    if args.rois:
                        args.rois.write_text(json.dumps(boxes))
    finally:
        stream.close()
        if not args.output:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
