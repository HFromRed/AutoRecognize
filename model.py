"""OpenCV rules, ANN features, and a CPU-only NumPy convolution network."""
import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from dataset import components, lit_mask


def features(images):
    result = []
    for image in images:
        mask = lit_mask(image)
        bars = len(components(mask, 3))
        grid = cv2.resize(mask.astype(np.float32), (6, 6), interpolation=cv2.INTER_AREA)
        result.append(np.r_[grid.ravel(), mask.mean() * 6, bars / 4])
    return np.asarray(result, dtype=np.float32)


def rule(image):
    count = len(components(lit_mask(image), 3))
    return 0 if count == 0 else 1 if count >= 3 else 2


def rgb_batch(images):
    return np.ascontiguousarray(images[..., ::-1], dtype=np.float32) / 255


class MiniLightNet:
    def __init__(self, seed=17):
        rng = np.random.default_rng(seed)
        self.params = {}
        for idx, (incoming, outgoing) in enumerate(((3, 8), (8, 16), (16, 32))):
            self.params[f"w{idx}"] = (rng.standard_normal((9 * incoming, outgoing))
                                     * np.sqrt(2 / (9 * incoming))).astype(np.float32)
            self.params[f"b{idx}"] = np.zeros(outgoing, np.float32)
        self.params["w3"] = (rng.standard_normal((32, 3)) * .2).astype(np.float32)
        self.params["b3"] = np.zeros(3, np.float32)

    def forward(self, x, training=False):
        cache = []
        for i in range(3):
            n, h, w, c = x.shape
            padded = np.pad(x, ((0,0), (1,1), (1,1), (0,0)))
            windows = sliding_window_view(padded, (3, 3), axis=(1, 2))
            columns = np.ascontiguousarray(windows).reshape(-1, c * 9)
            z = (columns @ self.params[f"w{i}"] + self.params[f"b{i}"]).reshape(n,h,w,-1)
            x = np.maximum(z, 0)
            positions = None
            if i < 2:
                blocks = x.reshape(n, h//2, 2, w//2, 2, -1)
                blocks = blocks.transpose(0,1,3,5,2,4).reshape(n,h//2,w//2,-1,4)
                if training:
                    positions = blocks.argmax(axis=-1)
                x = blocks.max(axis=-1)
            if training:
                cache.append((columns, z > 0, positions, c))
        pooled = x.mean((1, 2))
        logits = pooled @ self.params["w3"] + self.params["b3"]
        scores = np.exp(logits - logits.max(axis=1, keepdims=True))
        probabilities = scores / scores.sum(axis=1, keepdims=True)
        return probabilities, (cache, pooled) if training else None

    def gradients(self, probabilities, labels, cache):
        layers, pooled = cache
        delta = probabilities.copy()
        delta[np.arange(len(labels)), labels] -= 1
        delta /= len(labels)
        gradients = {"w3": pooled.T @ delta, "b3": delta.sum(axis=0)}
        delta = delta @ self.params["w3"].T
        h, w = layers[-1][1].shape[1:3]
        delta = np.broadcast_to(delta[:,None,None,:] / (h * w), layers[-1][1].shape)
        for i in reversed(range(3)):
            columns, live, positions, channels = layers[i]
            n, h, w, out = live.shape
            if positions is not None:
                blocks = np.zeros((*delta.shape, 4), dtype=np.float32)
                np.put_along_axis(blocks, positions[...,None], delta[...,None], axis=-1)
                delta = blocks.reshape(n,h//2,w//2,out,2,2).transpose(0,1,4,2,5,3)
                delta = delta.reshape(live.shape)
            delta = (delta * live).reshape(-1, out)
            gradients[f"w{i}"] = columns.T @ delta
            gradients[f"b{i}"] = delta.sum(axis=0)
            if i:
                patch = (delta @ self.params[f"w{i}"].T).reshape(n,h,w,channels,3,3)
                padded = np.zeros((n,h+2,w+2,channels), dtype=np.float32)
                for y in range(3):
                    for x in range(3):
                        padded[:,y:y+h,x:x+w] += patch[...,y,x]
                delta = padded[:,1:-1,1:-1]
        return gradients

    def save(self, path):
        np.savez(path, **self.params)

    @classmethod
    def load(cls, path):
        model = cls()
        with np.load(path) as weights:
            for key, value in model.params.items():
                if weights[key].shape != value.shape:
                    raise ValueError(f"Invalid shape of {key}")
            model.params = dict(weights)
        return model
