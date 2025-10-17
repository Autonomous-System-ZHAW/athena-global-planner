# (c) robotics.snowcron.com
# Use: MIT license
# https://robotics.snowcron.com/robotics_ros2/multi_bot_nav_03_astar_grid.htm


import math
import cv2
import numpy as np
import yaml
from rclpy.impl.rcutils_logger import RcutilsLogger

THRESHOLD = 100


class AStar:
    """
    This class implements a simple A* path planning algorithm on a 2D grid map.
    It considers a map where cells with values above a threshold are drivable
    and computes an optimal path from a start point to a goal point.
    """

    def __init__(self, logger: RcutilsLogger):
        self.logger = logger

        self.start = (0, 0)
        self.goal = (0, 0)
        self.treshold = THRESHOLD

        self.map = None
        self.cost_map = None

    def get_neighbors(self, node, height, width):
        """
        Get all valid neighboring nodes of a given node.

        A neighbor is considered valid if:
        - It lies within the map boundaries.
        - Its map value is greater than the threshold (drivable cell).

        Args:
            node (tuple[int, int]): Current node as (row, column).
            height (int): Height of the map (number of rows).
            width (int): Width of the map (number of columns).

        Returns:
            list[tuple[int, int]]: A list of valid neighbor nodes.
        """

        r, c = node

        # We can move sideways or diagonal
        directions = [(r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)]

        neighbors = []
        for r, c in directions:
            # Note how we ignore nodes that are not drivable
            if 0 <= r < height and 0 <= c < width and self.map[r, c] > self.treshold:
                neighbors.append((r, c))

        return neighbors

    def astar(self, inflated_map, start_point, goal_point):
        """
        Run the A* pathfinding algorithm on the given map.

        The algorithm searches for the lowest-cost path between the
        start and goal points, using both the cost map and a heuristic
        function to guide the search.

        Args:
            inflated_map (np.ndarray): The occupancy grid with inflated obstacles.
            start_point (tuple[int, int]): Starting node (row, column).
            goal_point (tuple[int, int]): Goal node (row, column).

        Returns:
            list[tuple[int, int]] | None: The computed path as a list of
            (row, column) nodes from start to goal, or None if no path is found.
        """

        # We keep track of visited nodes,
        # as well as nodes next to them
        height, width = inflated_map.shape

        self.logger().info(f"height {height}")
        self.logger().info(f"width {width}")

        self.start = start_point
        self.goal = goal_point

        self.logger().info(f"start point {start_point}")
        self.logger().info(f"goal point {goal_point}")

        self.map = inflated_map

        self.cost_map = 255.0 / np.maximum(self.map, 1)

        openset = set()
        closedset = set()
        openset.add(self.start)

        # This set will be used to backtrack the solution,
        # so after we reach our destination, we can get
        # a "winner" path

        came_from = {}

        # Scores used to calculate rating

        g_score = {self.start: 0}
        f_score = {self.start: self._heuristic(self.start, self.goal)}

        # Here comes a rather traditional breath first solution

        while openset:

            # We pick the candidate with smallest "price"
            current = min(openset, key=lambda x: f_score[x])

            # If the goal reached, backtrack our stepss
            # and get the solution
            if current == self.goal:
                path = []
                while current in came_from:
                    path.append(current)
                    current = came_from[current]

                return path[::-1]

            # Done with node; move it from one set to another
            openset.remove(current)
            closedset.add(current)

            # For neighbours, calculate ratings
            for neighbor in self.get_neighbors(current, height, width):
                tentative_g_score = (
                    g_score[current] + self.cost_map[neighbor[0], neighbor[1]]
                )
                if neighbor in closedset and tentative_g_score >= g_score[neighbor]:
                    continue

                if neighbor not in openset or tentative_g_score < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g_score
                    f_score[neighbor] = g_score[neighbor] + self._heuristic(
                        neighbor, self.goal
                    )

                    if neighbor not in openset:
                        openset.add(neighbor)

        return None

    def _heuristic(self, a, b):
        # Note: we can use Manhattan distance instead
        return math.sqrt((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2)
