#!/usr/bin/env python3
"""
Convert an ORB-SLAM3 point-cloud PLY into a voxel map.

Outputs:
  voxels.ply       voxel cubes (for 3D viewing)
  voxel_map.npz    occupied voxel indices + grid metadata

Install:
  python3 -m pip install open3d numpy
Usage:
  python3 cloud_to_voxels.py stereo_reconstruction.ply --voxel 0.05
"""

import argparse
import numpy as np
import open3d as o3d


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", nargs="?", default="stereo_reconstruction.ply")
    parser.add_argument("--voxel", type=float, default=0.05,
                        help="Voxel edge length in point-cloud units (default: 0.05)")
    parser.add_argument("--no-filter", action="store_true",
                        help="Skip statistical outlier removal")
    parser.add_argument("--output-prefix", default="voxel_map")
    args = parser.parse_args()

    if args.voxel <= 0:
        parser.error("--voxel must be positive")

    cloud = o3d.io.read_point_cloud(args.input)
    if cloud.is_empty():
        raise SystemExit(f"No points found in {args.input}")

    print(f"Loaded {len(cloud.points):,} points")
    print(f"Bounds:\n{cloud.get_axis_aligned_bounding_box()}")

    if not args.no_filter and len(cloud.points) >= 30:
        cloud, kept = cloud.remove_statistical_outlier(
            nb_neighbors=20, std_ratio=2.0
        )
        print(f"After outlier removal: {len(cloud.points):,} points")

    # Each occupied voxel represents a cell containing at least one point.
    grid = o3d.geometry.VoxelGrid.create_from_point_cloud(
        cloud, voxel_size=args.voxel
    )
    voxels = grid.get_voxels()
    if not voxels:
        raise SystemExit("Voxelization produced no occupied cells.")

    indices = np.asarray([v.grid_index for v in voxels], dtype=np.int32)
    origin = np.asarray(grid.origin, dtype=np.float64)

    # Save the actual voxel cubes as a PLY for MeshLab / CloudCompare.
    voxel_ply = f"{args.output_prefix}.ply"
    if not o3d.io.write_voxel_grid(voxel_ply, grid):
        raise SystemExit(f"Failed to write {voxel_ply}")

    # Save a compact occupancy representation. Grid indices are integer
    # coordinates relative to origin; all unlisted cells are unknown,
    # NOT known-free space.
    npz_path = f"{args.output_prefix}.npz"
    np.savez_compressed(
        npz_path,
        occupied_indices=indices,
        origin=origin,
        voxel_size=np.float64(args.voxel),
        point_cloud_bounds=np.asarray(
            cloud.get_axis_aligned_bounding_box().get_box_points()
        ),
    )

    print(f"\nOccupied voxels: {len(indices):,}")
    print(f"Voxel size:      {args.voxel:g} point-cloud units")
    print(f"Grid origin:     {origin}")
    print(f"Saved:           {voxel_ply}")
    print(f"Saved:           {npz_path}")
    print("\nOpening 3D voxel viewer. Close the window to exit.")

    frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
        size=max(args.voxel * 5, 0.1)
    )
    o3d.visualization.draw_geometries(
        [grid, frame],
        window_name=f"Voxel map ({args.voxel:g} units)",
        width=1280,
        height=800,
    )


if __name__ == "__main__":
    main()
