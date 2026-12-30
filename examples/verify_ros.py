"""Receive two actual ROS messages from the demo and validate the stream."""

import time

import numpy as np
import rclpy
from rclpy.node import Node

from vjepa2_msgs.msg import VideoEmbedding


def main():
    rclpy.init()
    node = Node("check_vjepa2")
    received = []
    node.create_subscription(VideoEmbedding, "vjepa2/embedding", received.append, 5)
    try:
        timeout = time.monotonic() + 90
        while len(received) < 2 and time.monotonic() < timeout:
            rclpy.spin_once(node, timeout_sec=1.0)
        assert len(received) >= 2, "Timed out waiting for demo embeddings"
        for msg in received:
            assert msg.header.frame_id == "demo_optical_frame"
            assert msg.frame_count == 8 and msg.model_id == "tiny-random"
            assert len(msg.embedding) == 64 and np.isclose(np.linalg.norm(msg.embedding), 1.0)
            assert msg.inference_ms > 0
            assert (msg.first_stamp.sec, msg.first_stamp.nanosec) < (
                msg.header.stamp.sec,
                msg.header.stamp.nanosec,
            )
        a, b = received[-2:]
        expected = 1 - np.dot(a.embedding, b.embedding)
        assert b.has_previous and np.isclose(b.cosine_distance, expected, atol=1e-6)
        print(f"ROS 2 round trip passed. Received {len(received)} clips.")
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
