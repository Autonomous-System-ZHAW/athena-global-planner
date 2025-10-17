import numpy as np
from rclpy.impl.rcutils_logger import RcutilsLogger

ANGLE_FAST_SECTOR = 0.5
ANGLE_MIDDLE_SECTOR = 5.0
SLOW_SECTOR = 1.0
MIDDLE_SECTOR = 1.0  # 1.25
FAST_SECTOR = 1.3  # 1.5


class CalculationSpeedSectors:
    """
    This class calculates speed sectors for a given path based on
    the curvature of the path points. Each path point is assigned
    a speed sector (FAST, MIDDLE, or SLOW) depending on the angle
    formed by consecutive segments.
    """

    def __init__(self, logger: RcutilsLogger):
        self.logger = logger
        self.world_path_with_speed_sector = []

    def calculate_path_point_with_speed_sector(self, path_points):
        """
        Assign a speed sector to each path point based on curvature.

        For each triplet of consecutive path points (p1, p2, p3),
        the angle between the vectors (p2 - p1) and (p3 - p2) is computed.
        Depending on the angle, the corresponding path point is assigned
        to a speed sector (FAST, MIDDLE, or SLOW).

        Args:
            path_points (list[list[float]] | np.ndarray):
                A list or array of path points in 2D space [[x, y], ...].

        Returns:
            list[tuple[list[float], float]]:
                The path with speed sector annotations. Each element is a tuple:
                ([x, y], speed_sector).
        """

        n = len(path_points)

        for i in range(n):
            p1 = np.array(path_points[i])
            p2 = np.array(path_points[(i + 1) % n])
            p3 = np.array(path_points[(i + 2) % n])

            v1 = p2 - p1
            v2 = p3 - p2

            if np.linalg.norm(v1) == 0 or np.linalg.norm(v2) == 0:
                angle = 0
            else:
                # clip the value, since tan cannot be greater than 1.0 or smaller than -1.0.
                angle = np.arccos(
                    np.clip(
                        np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)),
                        -1.0,
                        1.0,
                    )
                )

            segment = p1.tolist()
            self.__determine_sector(angle, segment)

        return self.world_path_with_speed_sector

    def __determine_sector(self, angle, segment):
        if angle <= np.deg2rad(ANGLE_FAST_SECTOR):
            self.world_path_with_speed_sector.append((segment, FAST_SECTOR))
        elif angle <= np.deg2rad(ANGLE_MIDDLE_SECTOR):
            self.world_path_with_speed_sector.append((segment, MIDDLE_SECTOR))
        else:
            self.world_path_with_speed_sector.append((segment, SLOW_SECTOR))
