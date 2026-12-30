# Camera frame and timestamp of the last image in this clip.
std_msgs/Header header
builtin_interfaces/Time first_stamp
uint32 frame_count
string model_id
# L2-normalized mean of spatiotemporal encoder tokens.
float32[] embedding
# Distance to the previous published clip in the same stream, in [0, 2].
bool has_previous
float32 cosine_distance
float32 inference_ms
