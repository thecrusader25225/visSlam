#!/usr/bin/env python3
"""
Interactive PLY point-cloud viewer with depth colouring.

Controls:
  W / S       Move camera forward / backward
  A / D       Strafe camera left / right
  R / F       Move camera up / down
  Arrow keys  Orbit around the point-cloud centre
  Q / E       Roll camera
  Mouse drag  Rotate/orbit (trackball)
  Mouse wheel Zoom
  1 / 2 / 3   Front / side / top view
  0           Reset camera
  Esc         Quit

The interactive orientation cube in the lower-left corner can also be clicked
to snap to standard views.

Install:
  python -m pip install pyvista vtk numpy matplotlib

Examples:
  python ply_depth_viewer.py dense_stereo_voxels.ply
  python ply_depth_viewer.py dense_stereo_voxels.ply --mode z
  python ply_depth_viewer.py dense_stereo_voxels.ply --mode radial --min 0.5 --max 5
"""

import argparse
from pathlib import Path

import numpy as np
import pyvista as pv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors, cm


def main():
    parser = argparse.ArgumentParser(description="Interactive depth-coloured PLY viewer")
    parser.add_argument("ply", type=Path)
    parser.add_argument("--mode", choices=("radial", "z"), default="radial")
    parser.add_argument("--origin", nargs=3, type=float, default=(0, 0, 0))
    parser.add_argument("--min", dest="vmin", type=float, default=None)
    parser.add_argument("--max", dest="vmax", type=float, default=None)
    parser.add_argument("--percentiles", nargs=2, type=float, default=(2, 98))
    parser.add_argument("--cmap", default="turbo")
    parser.add_argument("--point-size", type=float, default=3.0)
    parser.add_argument("--save", type=Path, default=None,
                        help="Save a new coloured PLY before opening the viewer")
    parser.add_argument("--background", default="#101722")
    args = parser.parse_args()

    if not args.ply.is_file():
        raise SystemExit(f"PLY file not found: {args.ply}")

    cloud = pv.read(str(args.ply))
    if not isinstance(cloud, pv.PolyData) or cloud.n_points == 0:
        raise SystemExit("Could not read a non-empty point cloud from the PLY.")

    points = np.asarray(cloud.points)
    finite = np.isfinite(points).all(axis=1)
    if not finite.all():
        cloud = cloud.extract_points(finite, adjacent_cells=False)
        points = np.asarray(cloud.points)

    if args.mode == "radial":
        origin = np.asarray(args.origin, dtype=np.float64)
        values = np.linalg.norm(points - origin[None, :], axis=1)
        label = "Distance from origin"
        unit = "m (if PLY coordinates are metres)"
    else:
        values = points[:, 2]
        label = "Z coordinate"
        unit = "PLY coordinate units"

    lo_p, hi_p = args.percentiles
    auto_min, auto_max = np.percentile(values, [lo_p, hi_p])
    vmin = auto_min if args.vmin is None else args.vmin
    vmax = auto_max if args.vmax is None else args.vmax
    if not vmax > vmin:
        raise SystemExit("Colour max must be greater than colour min.")

    norm = colors.Normalize(vmin=vmin, vmax=vmax, clip=True)
    cmap = matplotlib.colormaps[args.cmap]
    rgb = (cmap(norm(values))[:, :3] * 255).astype(np.uint8)
    cloud.point_data["DepthRGB"] = rgb
    cloud.point_data["DepthValue"] = values.astype(np.float32)

    print(f"Loaded {cloud.n_points:,} points from {args.ply}")
    print(f"Colouring: {label}; range {vmin:.3f} to {vmax:.3f} {unit}")
    print("")
    print("Hold W/S forward/back | A/D strafe | R/F up/down")
    print("Hold arrows to orbit | hold Q/E to roll | mouse drag orbit | wheel zoom")
    print("Orientation cube: click a face/edge/corner to snap the view.")

    if args.save:
        cloud.save(str(args.save))
        print(f"Saved coloured point cloud: {args.save}")

    # Save a matching colour scale image.
    bar_path = args.ply.with_name(args.ply.stem + "_colorbar.png")
    fig, ax = plt.subplots(figsize=(2.0, 5.5))
    sm = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=ax)
    cb.set_label(f"{label}\n{unit}")
    fig.tight_layout()
    fig.savefig(bar_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved colour scale: {bar_path}")

    plotter = pv.Plotter(window_size=(1500, 950), title="Depth-coloured PLY viewer")
    plotter.set_background(args.background)
    plotter.add_mesh(
        cloud,
        scalars="DepthRGB",
        rgb=True,
        render_points_as_spheres=False,
        point_size=args.point_size,
        lighting=False,
    )
    plotter.add_axes(line_width=2)
    plotter.add_camera_orientation_widget()

    centre = np.asarray(cloud.center)
    bounds = cloud.bounds
    diagonal = np.linalg.norm([
        bounds[1] - bounds[0],
        bounds[3] - bounds[2],
        bounds[5] - bounds[4],
    ])
    distance = max(diagonal * 1.8, 1.0)
    plotter.camera_position = [
        centre + np.array([distance, -distance, distance * 0.65]),
        centre,
        (0, 0, 1),
    ]
    plotter.enable_trackball_style()

    # Continuous keyboard movement: track key-down/key-up state and update
    # the camera on a VTK timer, rather than moving once per key press.
    import time

    move_speed = max(diagonal * 0.65, 0.5)  # world units per second
    orbit_speed = 90.0                      # degrees per second
    roll_speed = 90.0                       # degrees per second
    pressed = set()
    last_tick = time.perf_counter()
    interactor = plotter.iren.interactor

    def on_key_press(obj, _event):
        key = obj.GetKeySym()
        if key:
            pressed.add(key.lower())

    def on_key_release(obj, _event):
        key = obj.GetKeySym()
        if key:
            pressed.discard(key.lower())

    def camera_basis():
        pos = np.asarray(plotter.camera.position, dtype=float)
        focal = np.asarray(plotter.camera.focal_point, dtype=float)
        up = np.asarray(plotter.camera.up, dtype=float)
        forward = focal - pos
        forward /= max(np.linalg.norm(forward), 1e-12)
        right = np.cross(forward, up)
        right /= max(np.linalg.norm(right), 1e-12)
        up = np.cross(right, forward)
        up /= max(np.linalg.norm(up), 1e-12)
        return pos, focal, right, up, forward

    def timer_callback(_obj, _event):
        nonlocal last_tick
        now = time.perf_counter()
        dt = min(now - last_tick, 0.05)  # avoid large jumps after window stalls
        last_tick = now
        if not pressed:
            return

        pos, focal, right, up, forward = camera_basis()
        delta = np.zeros(3, dtype=float)

        if "w" in pressed:
            delta += forward
        if "s" in pressed:
            delta -= forward
        if "a" in pressed:
            delta -= right
        if "d" in pressed:
            delta += right
        if "r" in pressed:
            delta += up
        if "f" in pressed:
            delta -= up

        norm = np.linalg.norm(delta)
        if norm > 1e-9:
            delta = delta / norm * move_speed * dt
            plotter.camera.position = pos + delta
            plotter.camera.focal_point = focal + delta

        # Arrow keys continuously orbit around the camera focal point.
        if "left" in pressed:
            plotter.camera.Azimuth(-orbit_speed * dt)
        if "right" in pressed:
            plotter.camera.Azimuth(orbit_speed * dt)
        if "up" in pressed:
            plotter.camera.Elevation(orbit_speed * dt)
        if "down" in pressed:
            plotter.camera.Elevation(-orbit_speed * dt)
        if "q" in pressed:
            plotter.camera.Roll(-roll_speed * dt)
        if "e" in pressed:
            plotter.camera.Roll(roll_speed * dt)

        plotter.camera.OrthogonalizeViewUp()
        plotter.render()

    interactor.AddObserver("KeyPressEvent", on_key_press)
    interactor.AddObserver("KeyReleaseEvent", on_key_release)
    interactor.AddObserver("TimerEvent", timer_callback)
    interactor.CreateRepeatingTimer(16)  # ~60 updates/sec

    def set_view(position_offset, view_up):
        plotter.camera_position = [
            centre + np.asarray(position_offset) * distance,
            centre,
            view_up,
        ]
        plotter.render()

    plotter.add_key_event("1", lambda: set_view((0, -1, 0), (0, 0, 1)))
    plotter.add_key_event("2", lambda: set_view((1, 0, 0), (0, 0, 1)))
    plotter.add_key_event("3", lambda: set_view((0, 0, 1), (0, 1, 0)))
    plotter.add_key_event("0", lambda: plotter.reset_camera())

    plotter.show()


if __name__ == "__main__":
    main()
