std_msgs/Header header
# Alert category: "pest" (leaf/flower/fruit disease) or "weed" (ground weed)
string target_type
string class_name
float32 confidence
# [x, y, width, height] in image pixels
float32[4] bbox
# Estimated target position in the map frame
geometry_msgs/Point estimated_position
