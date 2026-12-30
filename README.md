# V-JEPA 2 for ROS 2

[![ROS 2 Jazzy](https://github.com/NirvikMazumdar/vjepa2_ros2/actions/workflows/test.yml/badge.svg)](https://github.com/NirvikMazumdar/vjepa2_ros2/actions/workflows/test.yml)

Turn a live camera stream or a bag replay into timestamped video embeddings.
Use the cosine distance between successive clips to find moments worth reviewing
in a robot run. A synthetic camera and a small offline model let you test the
entire ROS pipeline on CPU.

```text
/image              8 frames, stride 4      V-JEPA 2          /vjepa2/embedding
sensor_msgs/Image ───► rolling window ───► video encoder ───► VideoEmbedding
                       camera stamps         mean + L2         vector + distance
```

This package exposes the encoder. It does not predict actions or control a robot.
The default `tiny-random` model has random weights for plumbing tests. Use the
pretrained checkpoint for learned features.

## Try it without ROS

From the repository root with Python 3.12, an isolated environment and enough
disk space for PyTorch, run the following commands. Skip the torch install line
if your environment already has a suitable PyTorch build.

```bash
python3 -m venv .venv
source .venv/bin/activate
# Linux CPU. On macOS use python -m pip install torch
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
PYTHONPATH=vjepa2_ros python examples/offline.py
```

The example moves a square through 12 frames. With an eight-frame window, the
two clips end at 0.7 and 1.1 seconds. Both have 64 components. The first
distance is undefined because there is no previous clip.

## Build on ROS 2 Jazzy

Use Ubuntu 24.04 with ROS 2 Jazzy installed. Start in a fresh shell in the
repository root. The system interpreter must match `rclpy`. Keep the virtual
environment outside the colcon workspace.

```bash
source /opt/ros/jazzy/setup.bash
sudo apt install python3-venv python3-colcon-common-extensions ros-jazzy-sensor-msgs ros-jazzy-rosidl-default-generators ros-jazzy-ros2launch
python3 -m venv --system-site-packages ~/venvs/vjepa2
source ~/venvs/vjepa2/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python "$(command -v colcon)" build --packages-up-to vjepa2_ros
source install/setup.bash
```

In each new terminal, source ROS, the virtual environment and `install/setup.bash`
as above. Run these commands in separate terminals.

```bash
# 1. Synthetic camera at 10 Hz
ros2 run vjepa2_ros demo_camera
# 2. Encoder, offline by default
ros2 run vjepa2_ros encode
# 3. Inspect the result, or run python examples/verify_ros.py
ros2 topic echo /vjepa2/embedding --once
```

## Use a real camera and learned features

Stop the demo encoder first. The first online run downloads the
[ViT-L checkpoint](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256)
to the Hugging Face cache. Allow several GB of disk and RAM. Camera data stays
on the host running inference and the ROS graph. Use a trusted ROS network.

```bash
ros2 run vjepa2_ros encode --ros-args \
  -r image:=/camera/color/image_raw \
  -p model_id:=facebook/vjepa2-vitl-fpc64-256 \
  -p offline:=false -p device:=cpu
```

After caching the weights, leave out `-p offline:=false`. For NVIDIA inference
use a CUDA-enabled PyTorch build and `-p device:=cuda`. For a pretrained test
without a camera, run `PYTHONPATH=vjepa2_ros python examples/offline.py --pretrained`.

## Isaac Sim camera

Follow NVIDIA's [ROS 2 Cameras tutorial](https://docs.isaacsim.omniverse.nvidia.com/latest/ros2_tutorials/tutorial_series/tutorial_ros2_camera.html)
to publish an uncompressed RGB8 image on `/rgb`. Use the same ROS domain for
both processes and press Play. In a separate ROS shell, run

```bash
ros2 topic info /rgb -v
ros2 launch vjepa2_ros isaac_rgb.launch.xml
```

This starts the encoder only. It uses the camera's source timestamps, so it
works without a separate clock subscription. Override the topic with
`image_topic:=/front/rgb`. For a cached model and CUDA-enabled PyTorch, use

```bash
ros2 launch vjepa2_ros isaac_rgb.launch.xml device:=cuda model_id:=facebook/vjepa2-vitl-fpc64-256
```

Check `ros2 topic echo /vjepa2/embedding --once --no-arr` in another shell.
Look for the simulated camera frame and advancing timestamps. If images are
spaced more than 500 ms apart in simulation time, increase `max_gap_ms` to
cover one frame interval. Keep one encoder per camera and remap the output
for multi-camera scenes. A rewind starts a fresh comparison.

CI substitutes the demo camera on `/rgb` to exercise this launch file.
Rendering in Isaac Sim and CUDA throughput require separate hardware tests.

## Example result

The [CPU smoke test](https://github.com/NirvikMazumdar/vjepa2_ros2/actions/runs/52707304146)
used the same moving square as the offline example. The pretrained encoder
produced these values on two consecutive clips.

| Input frame indices | Final timestamp | Vector length | Cosine distance |
|---|---:|---:|---:|
| 0–7 | 0.7 s | 1,024 | No previous clip |
| 4–11 | 1.1 s | 1,024 | 0.001960 |

This checks the model and tensor shapes. Real-world retrieval quality and
throughput require separate benchmarks.

## Interface

| Startup parameter | Default | Behavior |
|---|---|---|
| `clip_length` | 8 | Even number of accepted frames, 2–64 |
| `stride` | 4 | Frames advanced per clip, 1 through clip length |
| `max_gap_ms` | 500 | Reset across a larger timestamp gap |
| `model_id` | `tiny-random` | Tiny smoke test or the ViT-L ID above |
| `device` | `cpu` | PyTorch device |
| `offline` | `true` | Load only local weights |

The input `image` accepts RGB8, BGR8, RGBA8, BGRA8 and mono8 raw images with
row padding. Use increasing acquisition timestamps and a single frame ID.
The subscriber uses best-effort delivery with depth one. An inference worker
keeps one waiting clip and replaces it on overload. Output intervals can grow
when the encoder falls behind.

The reliable [VideoEmbedding](vjepa2_msgs/msg/VideoEmbedding.msg) topic
`vjepa2/embedding` carries the source frame, first and last image stamps,
model ID, clip length, encoder runtime and a unit vector. The ViT-L path resizes
the short side to 292, center crops to 256, normalizes RGB, and averages all
encoder tokens before L2 normalization. It produces 1,024 components. Clip
length is measured in frames, so replay rates and dropped frames affect the
amount of motion in each clip.

`cosine_distance` is one minus the dot product with the last published vector.
Use it only when `has_previous` is true. Duplicate timestamps are ignored.
A clock rewind, long gap or camera frame change resets the comparison.
Lighting, camera motion and scene changes can all move the score. Calibrate on
your own recordings before using it as a retrieval signal.

## Tests and contributions

```bash
python -m pip install pytest ruff
python -m pytest -q
ruff check .
ruff format --check .
```

CI builds both packages on Jazzy and validates two live ROS messages using the
synthetic camera. Pretrained inference is an optional manual workflow input.
Bug reports are welcome. Include the ROS distribution, camera encoding, model
ID, and a minimal reproduction without private footage.

Independent integration using [Meta V-JEPA 2](https://github.com/facebookresearch/vjepa2)
through [Transformers](https://huggingface.co/docs/transformers/model_doc/vjepa2).
[MIT license](LICENSE) for this repository. No model weights are distributed.
