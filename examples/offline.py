"""Run two overlapping clips directly through the encoder."""

import argparse

from vjepa2_ros.demo import pattern
from vjepa2_ros.encoder import CHECKPOINT, Encoder
from vjepa2_ros.stream import Window, distance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pretrained", action="store_true", help="Download or reuse Meta's ViT-L checkpoint"
    )
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    model = Encoder(
        CHECKPOINT if args.pretrained else "tiny-random", args.device, offline=not args.pretrained
    )
    window = Window()
    previous = None
    for i in range(12):
        clip = window.add("demo", i * 100_000_000, model.prepare(pattern(i)))
        if clip is None:
            continue
        vector = model.encode(clip.frames)
        valid, change = distance(previous, vector)
        value = f"{change:.6f}" if valid else "n/a"
        print(
            f"{model.model_id}  t={clip.end / 1e9:.1f}s  dim={vector.size}  cosine_distance={value}"
        )
        previous = vector


if __name__ == "__main__":
    main()
