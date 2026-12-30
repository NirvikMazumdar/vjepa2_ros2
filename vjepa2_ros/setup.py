from setuptools import setup

setup(
    name="vjepa2_ros",
    version="0.1.0",
    packages=["vjepa2_ros"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/vjepa2_ros"]),
        ("share/vjepa2_ros", ["package.xml"]),
        ("share/vjepa2_ros/launch", ["launch/isaac_rgb.launch.xml"]),
    ],
    install_requires=["setuptools", "numpy", "Pillow", "torch>=2.6", "transformers==4.57.6"],
    maintainer="Nirvik Mazumdar",
    maintainer_email="44067145+NirvikMazumdar@users.noreply.github.com",
    description="Publish stamped V-JEPA 2 embeddings from ROS 2 camera clips.",
    license="MIT",
    entry_points={
        "console_scripts": [
            "encode = vjepa2_ros.node:main",
            "demo_camera = vjepa2_ros.demo:main",
        ]
    },
)
