"""A deterministic moving target for testing with no physical camera."""

import numpy as np


def pattern(index):
    image = np.zeros((120, 160, 3), dtype=np.uint8)
    image[:] = (22, 38, 61)
    x = 26 + index * 4 % 88
    image[46:74, x : x + 24] = (251, 164, 40)
    return image


def main(args=None):
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image

    rclpy.init(args=args)
    node = Node("vjepa2_demo_camera")
    pub = node.create_publisher(Image, "image", qos_profile_sensor_data)
    index = 0

    def send():
        nonlocal index
        rgb = pattern(index)
        index += 1
        msg = Image()
        msg.header.stamp = node.get_clock().now().to_msg()
        msg.header.frame_id = "demo_optical_frame"
        msg.height, msg.width = rgb.shape[:2]
        msg.step, msg.encoding = msg.width * 3, "rgb8"
        msg.data = rgb.tobytes()
        pub.publish(msg)

    node.create_timer(0.1, send)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
