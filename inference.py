"""Image-only plate classification shared by evaluation and visualization."""
import json
from pathlib import Path

import cv2
import numpy as np

from model import MiniLightNet, features, rgb_batch, rule

METHODS = ("opencv", "ann", "cnn")


class Classifier:
    def __init__(self, method, weights: Path):
        if method not in METHODS:
            raise ValueError(f"Unknown method: {method}")
        self.method = method
        self.size = json.loads((weights / "config.json").read_text())["size"]
        if method == "ann":
            self.model = cv2.ml.ANN_MLP_load(str(weights / "ann.xml"))
        elif method == "cnn":
            self.model = MiniLightNet.load(weights / "cnn-best.npz")

    def predict(self, images):
        images = np.asarray([cv2.resize(image, (self.size, self.size),
                                        interpolation=cv2.INTER_AREA) for image in images])
        if self.method == "opencv":
            return np.asarray([rule(image) for image in images]), None
        if self.method == "ann":
            _, logits = self.model.predict(features(images))
            exponent = np.exp(logits - logits.max(axis=1, keepdims=True))
            scores = exponent / exponent.sum(axis=1, keepdims=True)
        else:
            scores, _ = self.model.forward(rgb_batch(images))
        indices = scores.argmax(1)
        return indices, scores[np.arange(len(images)), indices]


if __name__ == "__main__":
    import argparse
    from dataset import CLASSES
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("crop", type=Path)
    parser.add_argument("--method", choices=METHODS, default="cnn")
    args = parser.parse_args()
    image = cv2.imread(str(args.crop))
    if image is None:
        parser.error("Cannot read crop")
    labels, scores = Classifier(args.method, args.weights).predict([image])
    print(CLASSES[labels[0]], None if scores is None else float(scores[0]))
