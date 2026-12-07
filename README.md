# ORB-SLAM3 live webcam integration (Ubuntu 22.04)

This is a small C++ webcam front-end for the official ORB-SLAM3 library.
It uses ORB-SLAM3's Pangolin viewer (`bUseViewer=true`) and saves monocular
camera/keyframe trajectories when stopped.

## 0. Assumptions

- Ubuntu 22.04 native desktop session (not a headless terminal).
- ORB-SLAM3 has already been built from the official repository.
- Camera is available as `/dev/video0`.
- The webcam delivers 640x480 BGR frames.
- `config/webcam.yaml` is only a placeholder. Calibrate your webcam before
  interpreting the map geometrically.

## 1. Dependencies

```bash
sudo apt update
sudo apt install -y build-essential cmake git pkg-config \
  libeigen3-dev libopencv-dev libboost-all-dev libssl-dev \
  libglew-dev libgl1-mesa-dev libwayland-dev libxkbcommon-dev \
  libegl1-mesa-dev libepoxy-dev libgtk-3-dev ffmpeg
```

## 2. Build Pangolin

```bash
cd ~
git clone --recursive https://github.com/stevenlovegrove/Pangolin.git
cd Pangolin
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_PANGOLIN_LIBOPENEXR=OFF
cmake --build build -j"$(nproc)"
sudo cmake --install build
sudo ldconfig
```

If CMake reports missing Pangolin dependencies, install the package named by
the error and rerun the configure command.

## 3. Build official ORB-SLAM3

```bash
cd ~
git clone https://github.com/UZ-SLAMLab/ORB_SLAM3.git
cd ORB_SLAM3
chmod +x build.sh
./build.sh
```

The official build script should produce `lib/libORB_SLAM3.so`.

## 4. Check camera access

```bash
ls -l /dev/video*
sudo usermod -aG video "$USER"
```

Log out and log back in after adding yourself to the `video` group.
Check the webcam independently:

```bash
ffplay -f video4linux2 -video_size 640x480 -i /dev/video0
```

Close ffplay before launching the SLAM program.

## 5. Build this webcam application

Extract this project, then:

```bash
cd orbslam3_webcam
cmake -S . -B build -DORB_SLAM3_ROOT="$HOME/ORB_SLAM3"
cmake --build build -j"$(nproc)"
```

If ORB-SLAM3 is somewhere else, replace `$HOME/ORB_SLAM3` with its absolute path.

## 6. Run

```bash
./build/webcam_mono \
  "$HOME/ORB_SLAM3/Vocabulary/ORBvoc.txt" \
  "$PWD/config/webcam.yaml" \
  0
```

The last argument is the camera index. Use `1` if your webcam is not index 0.

Press Ctrl+C in the terminal to stop. The application shuts down ORB-SLAM3
and writes:

- `CameraTrajectory.txt`
- `KeyFrameTrajectory.txt`

The monocular `SaveTrajectoryTUM()` API is not supported; this integration uses
the EuRoC trajectory export methods instead.

## 7. Calibration is required

The supplied YAML uses guessed focal lengths and zero distortion purely to
get the application running. It is NOT a calibrated camera model.

Calibrate at the exact resolution used by the app (640x480), then replace:
- `Camera1.fx`, `Camera1.fy`
- `Camera1.cx`, `Camera1.cy`
- `Camera1.k1`, `Camera1.k2`, `Camera1.p1`, `Camera1.p2`, `Camera1.k3`

Use a printed checkerboard with known inner-corner dimensions. Capture 15-25
sharp images at different tilts and positions, covering the full image area.
Do not use a calibration from a different resolution without scaling the
intrinsics correctly.

## 8. How to test

- Point at a textured room, not your face or a blank wall.
- Translate the camera slowly; pure rotation does not provide triangulation
  parallax for monocular depth.
- Keep motion smooth and avoid motion blur.
- Keep objects at multiple depths in view.
- Close the application with Ctrl+C so trajectory files are written.

## Limitations

Monocular SLAM has unknown global scale. The point cloud is sparse, not a dense
occupancy map, and this demo is not suitable for drone navigation or collision
avoidance. A metric warehouse map requires a depth/stereo sensor or another
scale source, plus calibration and a separate occupancy-mapping pipeline.

## Source/API notes

This app calls `ORB_SLAM3::System::TrackMonocular()` on each webcam frame.
The viewer is enabled in the `System` constructor. It calls `Shutdown()` before
saving trajectories. See the official ORB-SLAM3 README and `include/System.h`.
