"""Windowing and a one-slot work queue for live cameras."""

from collections import deque
from dataclasses import dataclass
from threading import Condition

import numpy as np


@dataclass(frozen=True)
class Clip:
    stream: int
    camera: str
    start: int
    end: int
    frames: tuple


class Window:
    def __init__(self, length=8, stride=4, max_gap_ns=500_000_000):
        if not 2 <= length <= 64 or length % 2:
            raise ValueError("clip_length must be even and between 2 and 64")
        if not 1 <= stride <= length or max_gap_ns <= 0:
            raise ValueError("Use 1 <= stride <= clip_length and a positive max_gap_ms")
        self.frames = deque(maxlen=length)
        self.stride = stride
        self.max_gap_ns = max_gap_ns
        self.stream = 0
        self.camera = None
        self.last_stamp = None

    def add(self, camera, stamp, frame):
        if self.last_stamp is not None:
            delta = stamp - self.last_stamp
            if camera != self.camera or delta < 0 or delta > self.max_gap_ns:
                self.frames.clear()
                self.stream += 1
            elif delta == 0:
                return None
        self.camera = camera
        self.last_stamp = stamp
        self.frames.append((stamp, frame))
        if len(self.frames) < self.frames.maxlen:
            return None
        clip = Clip(self.stream, camera, self.frames[0][0], stamp, tuple(x[1] for x in self.frames))
        for _ in range(self.stride):
            self.frames.popleft()
        return clip


def distance(previous, current):
    if previous is None:
        return False, 0.0
    return True, float(np.clip(1.0 - np.dot(previous, current), 0.0, 2.0))


class Latest:
    """Replace pending work while a slower consumer is encoding."""

    def __init__(self):
        self.condition = Condition()
        self.pending = None
        self.closed = False

    def put(self, clip):
        with self.condition:
            if self.closed:
                return
            self.pending = clip
            self.condition.notify()

    def take(self):
        with self.condition:
            self.condition.wait_for(lambda: self.closed or self.pending is not None)
            clip, self.pending = self.pending, None
            return clip

    def close(self):
        with self.condition:
            self.closed = True
            self.pending = None
            self.condition.notify_all()
