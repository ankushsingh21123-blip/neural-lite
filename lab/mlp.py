"""Tiny multi-layer perceptron in pure Python (no numpy). Backprop, SGD, sigmoid output."""
import math
import random


def sigmoid(x):
    if x < -60:
        return 0.0
    if x > 60:
        return 1.0
    return 1.0 / (1.0 + math.exp(-x))


def make_dataset(kind, n=200, seed=7):
    rnd = random.Random(seed)
    pts = []
    for _ in range(n):
        if kind == "xor":
            x, y = rnd.uniform(-1, 1), rnd.uniform(-1, 1)
            label = 1 if (x > 0) != (y > 0) else 0
        elif kind == "circle":
            x, y = rnd.uniform(-1, 1), rnd.uniform(-1, 1)
            label = 1 if x * x + y * y < 0.5 else 0
        elif kind == "blobs":
            label = rnd.randint(0, 1)
            cx = 0.6 if label else -0.6
            x, y = rnd.gauss(cx, 0.3), rnd.gauss(cx, 0.3)
        else:
            raise ValueError("kind must be xor, circle or blobs")
        pts.append(([x, y], label))
    return pts


class MLP:
    def __init__(self, n_in, hidden, seed=1):
        rnd = random.Random(seed)
        self.w1 = [[rnd.uniform(-1, 1) for _ in range(n_in)] for _ in range(hidden)]
        self.b1 = [0.0] * hidden
        self.w2 = [rnd.uniform(-1, 1) for _ in range(hidden)]
        self.b2 = 0.0

    def forward(self, x):
        h = [math.tanh(sum(w * xi for w, xi in zip(row, x)) + b) for row, b in zip(self.w1, self.b1)]
        out = sigmoid(sum(w * hi for w, hi in zip(self.w2, h)) + self.b2)
        return h, out

    def predict_proba(self, x):
        return self.forward(x)[1]

    def train_step(self, x, y, lr):
        h, out = self.forward(x)
        d_out = out - y  # gradient of cross-entropy wrt pre-sigmoid
        for j in range(len(self.w2)):
            d_h = d_out * self.w2[j] * (1 - h[j] ** 2)
            self.w2[j] -= lr * d_out * h[j]
            for i in range(len(x)):
                self.w1[j][i] -= lr * d_h * x[i]
            self.b1[j] -= lr * d_h
        self.b2 -= lr * d_out
        return -(y * math.log(max(out, 1e-12)) + (1 - y) * math.log(max(1 - out, 1e-12)))

    def fit(self, data, epochs=100, lr=0.1, seed=3):
        rnd = random.Random(seed)
        losses = []
        data = list(data)
        for _ in range(epochs):
            rnd.shuffle(data)
            total = sum(self.train_step(x, y, lr) for x, y in data)
            losses.append(total / len(data))
        return losses

    def accuracy(self, data):
        ok = sum(1 for x, y in data if (self.predict_proba(x) >= 0.5) == bool(y))
        return ok / len(data)

    def to_dict(self):
        return {"w1": self.w1, "b1": self.b1, "w2": self.w2, "b2": self.b2}

    @classmethod
    def from_dict(cls, d):
        m = cls(len(d["w1"][0]), len(d["w1"]))
        m.w1, m.b1, m.w2, m.b2 = d["w1"], d["b1"], d["w2"], d["b2"]
        return m
