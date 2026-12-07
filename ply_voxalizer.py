
#!/usr/bin/env python3

import argparse
from pathlib import Path

import numpy as np
import pyvista as pv


def main():

    parser = argparse.ArgumentParser(
        description="Convert a PLY point cloud into a Minecraft-style voxel map"
    )
    parser.add_argument(
    "--min-distance",
    type=float,
    default=0.5,
    help="Ignore points closer than this distance"
    )

    parser.add_argument(
        "--max-distance",
        type=float,
        default=4.0,
        help="Ignore points farther than this distance"
    )

    parser.add_argument(
        "--origin",
        nargs=3,
        type=float,
        default=(0, 0, 0),
        help="Reference origin for radial distance filtering"
    )

    parser.add_argument(
        "ply",
        type=Path,
        help="Input PLY point cloud"
    )

    parser.add_argument(
        "--voxel-size",
        type=float,
        default=0.05,
        help="Size of each cube in coordinate units (default: 0.05)"
    )

    parser.add_argument(
        "--min-points",
        type=int,
        default=2,
        help="Minimum points required to occupy a voxel (default: 2)"
    )

    parser.add_argument(
        "--color",
        choices=["height", "support"],
        default="height",
        help="Colour cubes by height or point support"
    )

    parser.add_argument(
        "--cmap",
        default="turbo",
        help="Matplotlib/PyVista-compatible colour map (default: turbo)"
    )

    parser.add_argument(
        "--no-edges",
        action="store_true",
        help="Disable cube outlines for faster rendering"
    )

    parser.add_argument(
        "--save",
        type=Path,
        default=None,
        help="Export voxelized mesh to a PLY file"
    )

    parser.add_argument(
        "--background",
        default="#101722"
    )

    args = parser.parse_args()

    # --------------------------------------------------
    # 1. Validate input
    # --------------------------------------------------

    if not args.ply.is_file():
        raise SystemExit(f"PLY file not found: {args.ply}")

    if args.voxel_size <= 0:
        raise SystemExit("Voxel size must be greater than zero.")

    if args.min_points < 1:
        raise SystemExit("Minimum points must be at least 1.")

    print(f"\nLoading: {args.ply}")

    cloud = pv.read(str(args.ply))

    if cloud.n_points == 0:
        raise SystemExit("PLY contains no points.")

    points = np.asarray(cloud.points, dtype=np.float64)

    # Remove invalid coordinates
    points = points[np.isfinite(points).all(axis=1)]

    # --------------------------------------------------
    # Distance-based filtering
    # --------------------------------------------------

    origin = np.asarray(args.origin, dtype=np.float64)

    distances = np.linalg.norm(
        points - origin[None, :],
        axis=1
    )

    distance_mask = (
        (distances >= args.min_distance) &
        (distances <= args.max_distance)
    )

    points = points[distance_mask]

    print(
        f"Points after distance filtering: {len(points):,}"
    )

    if len(points) == 0:
        raise SystemExit("No points within the selected distance range.")


    if len(points) == 0:
        raise SystemExit("No valid points found.")

    print(f"Input points: {len(points):,}")

    # --------------------------------------------------
    # 2. Establish voxel grid
    # --------------------------------------------------

    voxel_size = args.voxel_size

    grid_origin = points.min(axis=0)
    grid_max = points.max(axis=0)

    dimensions = np.ceil(
        (grid_max - grid_origin) / voxel_size
    ).astype(np.int64) + 1

    print(f"\nVoxel size: {voxel_size:.4f}")
    print(f"Grid dimensions: {dimensions}")

    # --------------------------------------------------
    # 3. Convert points into voxel coordinates
    # --------------------------------------------------

    voxel_indices = np.floor(
        (points - grid_origin) / voxel_size
    ).astype(np.int64)

    # Each unique coordinate represents one cube
    unique_voxels, counts = np.unique(
        voxel_indices,
        axis=0,
        return_counts=True
    )

    print(f"Unique occupied voxels: {len(unique_voxels):,}")

    # --------------------------------------------------
    # 4. Filter weakly supported voxels
    # --------------------------------------------------

    valid = counts >= args.min_points

    unique_voxels = unique_voxels[valid]
    counts = counts[valid]

    print(f"Voxels after filtering: {len(unique_voxels):,}")

    if len(unique_voxels) == 0:
        raise SystemExit(
            "No voxels remain. Try lowering --min-points."
        )

    # --------------------------------------------------
    # 5. Calculate cube centres
    # --------------------------------------------------

    centres = grid_origin + (
        unique_voxels + 0.5
    ) * voxel_size

    # --------------------------------------------------
    # 6. Create voxel point cloud
    # --------------------------------------------------

    voxel_cloud = pv.PolyData(centres)

    voxel_cloud["support"] = counts.astype(np.float32)
    voxel_cloud["height"] = centres[:, 2].astype(np.float32)

    # --------------------------------------------------
    # 7. Generate actual cube geometry
    # --------------------------------------------------

    cube = pv.Cube(
        center=(0, 0, 0),
        x_length=voxel_size,
        y_length=voxel_size,
        z_length=voxel_size
    )

    print("\nGenerating cube geometry...")

    voxel_mesh = voxel_cloud.glyph(
        geom=cube,
        scale=False,
        orient=False
    )

    print(f"Generated mesh: {voxel_mesh.n_cells:,} cells")

    # --------------------------------------------------
    # 8. Optional PLY export
    # --------------------------------------------------

    if args.save:
        voxel_mesh.save(str(args.save))
        print(f"Saved voxel mesh: {args.save}")

    # --------------------------------------------------
    # 9. Interactive visualization
    # --------------------------------------------------

    scalar = args.color

    plotter = pv.Plotter(
        window_size=(1500, 950),
        title="Minecraft Style - 3D Voxel Map"
    )

    plotter.set_background(args.background)

    plotter.add_mesh(
        voxel_mesh,
        scalars=scalar,
        cmap=args.cmap,
        show_edges=not args.no_edges,
        edge_color="#18212c",
        line_width=0.5,
        lighting=True,
        show_scalar_bar=True,
        scalar_bar_args={
            "title": "Height (Z)" if scalar == "height" else "Point support",
            "vertical": True,
            "title_font_size": 12,
            "label_font_size": 10
        }
    )

    plotter.add_axes(line_width=2)
    plotter.add_camera_orientation_widget()

    # --------------------------------------------------
    # 10. Camera setup
    # --------------------------------------------------

    centre = np.asarray(voxel_mesh.center)

    bounds = voxel_mesh.bounds

    diagonal = np.linalg.norm([
        bounds[1] - bounds[0],
        bounds[3] - bounds[2],
        bounds[5] - bounds[4]
    ])

    distance = max(diagonal * 1.8, 1.0)

    plotter.camera_position = [
        centre + np.array([
            distance,
            -distance,
            distance * 0.65
        ]),
        centre,
        (0, 0, 1)
    ]

    plotter.enable_trackball_style()

    # --------------------------------------------------
    # 11. Show
    # --------------------------------------------------

    print("\nControls:")
    print("Mouse drag : Rotate")
    print("Scroll     : Zoom")
    print("1          : Front view")
    print("2          : Side view")
    print("3          : Top view")
    print("0          : Reset camera")
    print("Q / ESC    : Quit")

    def set_view(offset, up):
        plotter.camera_position = [
            centre + np.asarray(offset) * distance,
            centre,
            up
        ]
        plotter.render()

    plotter.add_key_event(
        "1",
        lambda: set_view((0, -1, 0), (0, 0, 1))
    )

    plotter.add_key_event(
        "2",
        lambda: set_view((1, 0, 0), (0, 0, 1))
    )

    plotter.add_key_event(
        "3",
        lambda: set_view((0, 0, 1), (0, 1, 0))
    )

    plotter.add_key_event(
        "0",
        lambda: plotter.reset_camera()
    )

    plotter.show()


if __name__ == "__main__":
    main()
