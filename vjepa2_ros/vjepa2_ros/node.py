"""ROS 2 transport for the V-JEPA 2 encoder."""

from threading import Thread
from time import perf_counter

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image

from vjepa2_msgs.msg import VideoEmbedding

from .encoder import Encoder, decode
from .stream import Latest, Window, distance


class VideoNode(Node):
    def __init__(self):
        super().__init__("vjepa2")
        length = self.declare_parameter("clip_length", 8).value
        stride = self.declare_parameter("stride", 4).value
        gap_ms = self.declare_parameter("max_gap_ms", 500).value
        self.window = Window(length, stride, gap_ms * 1_000_000)
        model = self.declare_parameter("model_id", "tiny-random").value
        device = self.declare_parameter("device", "cpu").value
        offline = self.declare_parameter("offline", True).value
        if model == "tiny-random":
            self.get_logger().warning(
                "Random weights for transport tests only. Features have no trained meaning."
            )
        self.encoder = Encoder(model, device, offline)
        self.queue = Latest()
        self.output = self.create_publisher(VideoEmbedding, "vjepa2/embedding", 5)
        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST, depth=1, reliability=ReliabilityPolicy.BEST_EFFORT
        )
        self.create_subscription(Image, "image", self.on_image, qos)
        self.worker = Thread(target=self.run_encoder, name="vjepa2-inference")
        self.worker.start()
        self.get_logger().info(f"Listening on image with {model} on {device}")

    def on_image(self, image):
        stamp = image.header.stamp
        try:
            frame = self.encoder.prepare(decode(image))
        except ValueError as exc:
            self.get_logger().warning(str(exc), throttle_duration_sec=5.0)
            return
        clip = self.window.add(
            image.header.frame_id, stamp.sec * 1_000_000_000 + stamp.nanosec, frame
        )
        if clip is not None:
            self.queue.put(clip)

    def run_encoder(self):
        previous, stream = None, None
        while (clip := self.queue.take()) is not None:
            try:
                if clip.stream != self.window.stream:
                    continue
                start = perf_counter()
                vector = self.encoder.encode(clip.frames)
                elapsed = (perf_counter() - start) * 1000
                if clip.stream != self.window.stream or not rclpy.ok(context=self.context):
                    continue
                msg = VideoEmbedding()
                msg.header.frame_id = clip.camera
                msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(clip.end, 1_000_000_000)
                msg.first_stamp.sec, msg.first_stamp.nanosec = divmod(clip.start, 1_000_000_000)
                msg.frame_count = len(clip.frames)
                msg.model_id = self.encoder.model_id
                msg.embedding = vector.tolist()
                msg.inference_ms = elapsed
                msg.has_previous, msg.cosine_distance = distance(
                    previous if clip.stream == stream else None, vector
                )
                self.output.publish(msg)
                previous, stream = vector, clip.stream
            except (RuntimeError, ValueError, TypeError) as exc:
                if rclpy.ok(context=self.context):
                    self.get_logger().error(
                        f"Could not encode or publish clip: {exc}", throttle_duration_sec=5.0
                    )

    def destroy_node(self):
        self.queue.close()
        self.worker.join()
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = VideoNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
