import unittest
from utils.camera_conversion import pose


class TestPoseCompose(unittest.TestCase):
    def test_compose_empty_list_raises_value_error(self):
        with self.assertRaisesRegex(
            ValueError, "pose_list must contain at least one pose."
        ):
            pose.compose([])
