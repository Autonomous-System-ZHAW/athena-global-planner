import cv2 as cv
import yaml as yl
import numpy as np
import cv2
import time

from PIL import Image
from rclpy.impl.rcutils_logger import RcutilsLogger


NUMBER_LAYERS = 20
STEP_VALUE = 12
FINISH_LINE_OFFSET = 5
GOAL_POINT_OFFSET = 10


class PrepareMap:
    """
    This class handles loading and preparing a map for global path planning.
    It reads a map image and corresponding YAML metadata, inflates obstacles
    to account for robot size, sets start and goal points, and applies a
    finish line.
    """

    def __init__(
        self,
        logger: RcutilsLogger,
        map_name: str,
        map_dir: str = "/ros_ws/src/autonomous_rc_model_car/src/global_planner/maps",
    ):
        self.logger = logger
        self.map_name = map_name
        self.map_dir = map_dir

        self.resolution = 0.0
        self.origin = [0.0, 0.0, 0.0]
        self.inflated_map = None
        self._height = 0
        self.width = 0

        self.start = (0, 0)
        self.goal = (0, 0)
        self._initialize()

    def show_map(self, map):
        """
        Display the inflated map in a visualization window.

        Args:
            map (np.ndarray | None): The inflated map image to display.
                If None, a warning will be logged instead.
        """

        if map is not None:
            cv2.imshow("Inflated Map", map)
            cv2.waitKey(2)  # Wait 1 ms for window to refresh
        else:
            self.get_logger().warn("Inflated map is None, cannot display.")
        # time.sleep(100000)

    def show_point(self, point, map):
        """
        Visualize a single point on the inflated map.

        Args:
            point (tuple[int, int]): Coordinates of the point (x, y).
            map (np.ndarray): Inflated map image where the point should be drawn.
        """

        (x, y) = point
        cv2.circle(
            map,
            (int(y), int(x)),
            radius=3,
            color=(0, 255, 255),
            thickness=-1,
        )

        cv2.imshow("Inflated Map", map)
        cv2.waitKey(2)

    def _initialize(self):
        self._extract_values_yaml()
        self._prepare_map()
        self._set_start_point()
        self._set_goal_point()
        self._apply_finish_line()

    def _set_start_point(self):
        x_origin = self.origin[0]
        y_origin = self.origin[1]

        x_start = abs(x_origin) / self.resolution
        y_start = abs(abs(y_origin) / self.resolution - self._height)

        self.start = (int(y_start), int(x_start))
        self.logger().info(f"start {self.start}")

    def _set_goal_point(self):
        self.goal = (self.start[0], self.start[1] - GOAL_POINT_OFFSET)
        self.logger().info(f"goal {self.goal}")

    def _extract_values_yaml(self):
        yaml_path = f"{self.map_dir}/{self.map_name}.yaml"
        try:
            with open(yaml_path, "r") as f:
                data = yl.full_load(f)
        except FileNotFoundError:
            self.logger.error(f"YAML map file not found: {yaml_path}")
            raise

        self.resolution = data.get("resolution")
        self.origin = data.get("origin")

        self.logger().info(f"resolution {self.resolution}")
        self.logger().info(f"origin {self.origin}")

    def _apply_finish_line(self):
        x_down, y = self.start
        x_up, _ = self.start

        while True:
            changed = False

            if 0 <= x_down < self._height and 0 <= y - FINISH_LINE_OFFSET < self.width:
                if self.inflated_map[x_down, y - FINISH_LINE_OFFSET] > 0:
                    self.inflated_map[x_down, y - FINISH_LINE_OFFSET] = 0
                    x_down -= 1
                    changed = True

            if (
                0 <= x_up + 1 < self._height
                and 0 <= y - FINISH_LINE_OFFSET < self.width
            ):
                if self.inflated_map[x_up + 1, y - FINISH_LINE_OFFSET] > 0:
                    self.inflated_map[x_up + 1, y - FINISH_LINE_OFFSET] = 0
                    x_up += 1
                    changed = True

            if not changed:
                break

    def _prepare_map(self):
        image_path = f"{self.map_dir}/{self.map_name}.pgm"
        try:
            img = Image.open(image_path).convert("L")
        except FileNotFoundError:
            self.logger.error(f"Map image file not found: {image_path}")
            raise
        # Black (0) is occupied, white (254) is free (gray scale values)
        map_array = np.array(img)

        # clean up wrong points on the track
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        map_array = cv2.morphologyEx(map_array, cv2.MORPH_CLOSE, kernel)

        inflated_map = map_array.copy()

        # Black is free, white is occupied
        _, binary_map = cv.threshold(map_array, 0, 255, cv.THRESH_BINARY_INV)

        last_mask = binary_map.copy()

        for i in range(1, NUMBER_LAYERS + 1):
            kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * i, 2 * i))
            # extend with kernel
            inflated = cv.dilate(binary_map, kernel)

            # subtract ring from the last_mask
            ring = cv.subtract(inflated, last_mask)

            # only the white pixels in the ring are changed to the value i * STEP_VALUE
            inflated_map[ring == 255] = min(i * STEP_VALUE, 255)

            last_mask = inflated.copy()

        self._height, self.width = map_array.shape
        self.inflated_map = inflated_map

    @property
    def inflated(self):
        return self.inflated_map

    @property
    def start_point(self):
        return self.start

    @property
    def goal_point(self):
        return self.goal

    @property
    def map_resolution(self):
        return self.resolution

    @property
    def height(self):
        return self._height
