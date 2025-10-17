import bezier as bz
import numpy as np
from rclpy.impl.rcutils_logger import RcutilsLogger


class ConvertCoordinates:
    """
    This class provides functionality to convert a list of path points
    into world coordinates using Bezier curve interpolation. It maps
    local path points to a continuous curve and applies scaling and
    offsets to transform them into the global/world coordinate system.
    """

    def __init__(self, logger: RcutilsLogger):
        self.get_logger = logger

    def convert_into_world_coordinates(self, path, resolution, height, origin):
        """
        Convert a sequence of path points into world coordinates.

        Steps:
            1. Fit a Bezier curve through the given path points.
            2. Sample points along the curve (200 points).
            3. Swap x/y for coordinate system adjustment.
            4. Flip y-axis based on the map height.
            5. Scale points by the map resolution.
            6. Apply fixed offsets to align with the world frame.

        Args:
            path (list[list[float]] | np.ndarray):
                List of 2D points [[x, y], ...] representing the path.
            resolution (float): Map resolution (meters per pixel).
            height (int): Height of the map in pixels, used for axis flipping.
            origin (tuple[float, float]):
                World frame origin offset (x, y).

        Returns:
            np.ndarray:
                Array of transformed world coordinates with shape (N, 2).
        """

        nodes = np.asfortranarray(np.array(path).T, dtype=np.float64)
        curve = bz.Curve(nodes, degree=len(path) - 1)

        s_vals = np.linspace(0.0, 1.0, 200)
        curve_points = curve.evaluate_multi(s_vals).T

        curve_points = [(y, x) for (x, y) in curve_points]
        curve_points = np.array(curve_points)
        curve_points[:, 1] = height - curve_points[:, 1]

        world_path = curve_points * resolution
        world_path[:, 1] = origin[1] + world_path[:, 1]
        world_path[:, 0] = origin[0] + world_path[:, 0]

        return world_path
