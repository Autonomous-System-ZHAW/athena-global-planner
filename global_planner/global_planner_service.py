import rclpy
from rclpy.node import Node
from global_planner.astar import AStar
from global_planner.calculation_speed_sectors import CalculationSpeedSectors
from global_planner.convert_coordinates import ConvertCoordinates
from global_planner.prepare_map import PrepareMap
from custom_msgs_pkg.msg import PathPoint
from custom_msgs_pkg.srv import SetWaypoints
import numpy as np


class GlobalPlannerService(Node):
    """
    This ROS2 node provides a service to generate a global path between
    a start and goal point on a given map. The path is generated using
    A* search, converted into world coordinates, and assigned speed
    sectors based on curvature.
    """

    def __init__(self):
        super().__init__("global_planner")
        self.get_logger().info("Global Planner Service has been started")
        map_name = "global_map"
        self.prepare_map = PrepareMap(self.get_logger, map_name)
        self.astar = AStar(self.get_logger)
        self.convert_coordinates = ConvertCoordinates(self.get_logger)
        self.calculation_speed_sectors = CalculationSpeedSectors(self.get_logger)

        self.way_point_srv = self.create_service(
            SetWaypoints, "get_path", self.way_points_callback
        )

    def way_points_callback(self, request, response):
        """
        Handle incoming service request to compute a global path.

        This method:
            1. Retrieves the inflated map, start point, goal point,
               map resolution, and map height from `PrepareMap`.
            2. Computes a path on the map using the A* algorithm.
            3. Converts the path into world coordinates.
            4. Assigns speed sectors (FAST, MIDDLE, SLOW) based on curvature.
            5. Packages the results into `PathPoint` messages and fills
               the service response.

        Args:
            request (SetWaypoints.Request):
                Incoming request (not directly used, but follows ROS2 service signature).
            response (SetWaypoints.Response):
                Response object to be filled with the computed path.

        Returns:
            SetWaypoints.Response:
                Response containing:
                    - `success` (bool): True if path was generated.
                    - `message` (str): Informational message about the result.
                    - `path` (list[PathPoint]): Generated path with world
                      coordinates and speed sector annotations.
        """

        self.get_logger().info("Received request")

        inflated_map = self.prepare_map.inflated
        start_point = self.prepare_map.start_point
        goal_point = self.prepare_map.goal_point
        resolution = self.prepare_map.map_resolution
        origin = self.prepare_map.origin
        height = self.prepare_map.height

        path = self.astar.astar(inflated_map, start_point, goal_point)

        world_path = self.convert_coordinates.convert_into_world_coordinates(
            path, resolution, height, origin
        )

        self.get_logger().info("world path generated")

        path_with_speed_sector = (
            self.calculation_speed_sectors.calculate_path_point_with_speed_sector(
                world_path
            )
        )

        for pt in path_with_speed_sector:
            position = pt[0]  # [x, y]
            speed_sector = pt[1]

            path_point = PathPoint()
            path_point.x = float(position[0])
            path_point.y = float(position[1])
            path_point.speed_sector = float(speed_sector)

            response.path.append(path_point)

        response.success = True
        response.message = f"Path with {len(response.path)} points generated"
        return response


def main():
    rclpy.init()

    node = GlobalPlannerService()
    rclpy.spin(node)
    rclpy.shutdown()


if __name__ == "__main__":
    main()
