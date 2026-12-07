
import cv2
import numpy as np

source = "ov9281_stereo_calibration_checked/ov9281_stereo_calibrated.yaml"
output = "config/ov9281_stereo.yaml"

fs = cv2.FileStorage(source, cv2.FILE_STORAGE_READ)

T = fs.getNode("Stereo.T_c1_c2").mat()

if T is None or T.shape != (4, 4):
    raise RuntimeError("Invalid stereo extrinsic matrix")

# OpenCV left-to-right -> ORB-SLAM3 right-to-left
R = T[:3, :3]
t = T[:3, 3]

T_inv = np.eye(4, dtype=np.float32)
T_inv[:3, :3] = R.T
T_inv[:3, 3] = -R.T @ t

fs.release()

# Copy the original YAML, replacing only the extrinsic matrix.
with open(source, "r") as f:
    content = f.read()

start = content.index("Stereo.T_c1_c2:")
end = content.index("\nCamera.width:", start)

matrix_data = ", ".join(f"{x:.10f}" for x in T_inv.flatten())

replacement = f"""Stereo.T_c1_c2: !!opencv-matrix
   rows: 4
   cols: 4
   dt: f
   data: [{matrix_data}]"""

content = content[:start] + replacement + content[end:]

with open(output, "w") as f:
    f.write(content)

print("Created:", output)
print("Baseline:", np.linalg.norm(T_inv[:3, 3]), "m")
print("ORB-SLAM3 transform:")
print(T_inv)
