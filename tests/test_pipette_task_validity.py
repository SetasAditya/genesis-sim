"""CPU check of the shared task's lower bound and other validity predicates."""
import sys
import types
import unittest
import math as pymath
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is required")
class PipetteTaskValidityTests(unittest.TestCase):
    def test_hand_sanity_bound_keeps_other_validity_checks(self):
        math = types.ModuleType("isaaclab.utils.math")
        math.quat_apply = lambda q, v: v
        math.quat_apply_inverse = lambda q, v: v
        modules = {name: types.ModuleType(name) for name in ("isaaclab", "isaaclab.utils")}
        modules["isaaclab.utils.math"] = math
        with patch.dict(sys.modules, modules):
            from wetlab_isaaclab.tasks.pipette_task import CabinetPipetteTask, _joint_tolerances
            names = ["rj_dg_3_4", "R_arm_j1", "root_x_axis_joint", "rj_dg_future_prismatic"]
            tolerance = _joint_tolerances(names, "cpu")
            self.assertAlmostEqual(tolerance[0].item(), pymath.radians(12), places=7)
            self.assertAlmostEqual(tolerance[1].item(), pymath.radians(1), places=7)
            self.assertAlmostEqual(tolerance[2].item(), 1e-4, places=8)
            self.assertAlmostEqual(tolerance[3].item(), pymath.radians(1), places=7)
            n = 9
            q = torch.zeros((n, len(names)))
            q[0, 0] = 1 + pymath.radians(5)       # previously invalid, now allowed
            q[1, 0] = 1 + pymath.radians(11.9)    # below hand sanity bound
            q[2, 0] = 1 + pymath.radians(12.1)    # wild upper excursion
            q[3, 0] = -1 - pymath.radians(12.1)   # wild lower excursion
            q[4, 1] = 1 + pymath.radians(1.1)     # arm tolerance unchanged
            q[5, 2] = 1 + 1.1e-4                 # prismatic tolerance unchanged
            q[6, 0] = float("nan")                 # finite check unchanged
            q[8, 0] = 1 + tolerance[0]              # exact upper boundary is valid
            limits = torch.tensor([[[-1., 1.]]]).expand(n, len(names), 2)
            task = CabinetPipetteTask.__new__(CabinetPipetteTask)
            task.robot = types.SimpleNamespace(data=types.SimpleNamespace(
                joint_pos_limits=types.SimpleNamespace(torch=limits)))
            task.tolerance = tolerance
            pose = torch.tensor([0., 0., 0., 0., 0., 0., 1.]).repeat(n, 1)
            task.initial_cabinet = pose.clone()
            task.start_body = pose.clone()
            task.press_offset = torch.zeros((n, 3))
            task.press_started = torch.zeros(n, dtype=torch.bool)
            task.press = types.SimpleNamespace(update=lambda travel, force, pressing: torch.zeros(n, dtype=torch.bool))
            travel = torch.zeros(n); travel[7] = -.0011
            task.observe = lambda: {
                "robot_joint_pos": q, "pipette_pose": pose, "cabinet_pose": pose,
                "tube_axis": torch.tensor([[0., 0., 1.]]).expand(n, -1),
                "tube_opening": torch.zeros((n, 3)), "nozzle": torch.zeros((n, 3)),
                "plunger_travel": travel, "axial_force": torch.zeros(n), "palm_pose": None,
            }
            self.assertEqual(task.update()["valid"].tolist(), [True, True, False, False, False, False, False, False, True])

    def test_goal_ignores_roll_but_rejects_tilt_and_distance(self):
        # Unit quaternions use the native xyzw ordering. Use a torch-only rotation
        # implementation so this exercises the actual task without Isaac.
        def quat_apply(q, v):
            xyz = q[:, :3]
            t = 2 * torch.cross(xyz, v, dim=-1)
            return v + q[:, 3:] * t + torch.cross(xyz, t, dim=-1)

        rotations = types.ModuleType("isaaclab.utils.math")
        rotations.quat_apply = quat_apply
        rotations.quat_apply_inverse = lambda q, v: quat_apply(q * q.new_tensor([-1, -1, -1, 1]), v)
        modules = {name: types.ModuleType(name) for name in ("isaaclab", "isaaclab.utils")}
        modules["isaaclab.utils.math"] = rotations
        with patch.dict(sys.modules, modules):
            from wetlab_isaaclab.tasks.pipette_task import CabinetPipetteTask
            task = CabinetPipetteTask.__new__(CabinetPipetteTask)
            n = 5
            limits = torch.tensor([[[-1., 1.]]]).expand(n, -1, -1)
            task.robot = types.SimpleNamespace(data=types.SimpleNamespace(
                joint_pos_limits=types.SimpleNamespace(torch=limits)))
            task.tolerance = torch.tensor([.01])
            pose = torch.tensor([-.0016495, -.0000139, .16665, 0., 0., 0., 1.]).repeat(n, 1)
            for i, deg in ((1, 90), (2, 180)):
                half = pymath.radians(deg) / 2
                pose[i, 3:] = torch.tensor([0., 0., pymath.sin(half), pymath.cos(half)])
            half = pymath.radians(35) / 2
            pose[3, 3:] = torch.tensor([pymath.sin(half), 0., 0., pymath.cos(half)])
            pose[4, 0] += .051
            fixture = torch.tensor([0., 0., 0., 0., 0., 0., 1.]).repeat(n, 1)
            task.initial_cabinet = fixture.clone()
            task.start_body = pose.clone()
            task.press_offset = torch.zeros((n, 3))
            task.press_started = torch.zeros(n, dtype=torch.bool)
            task.press = types.SimpleNamespace(update=lambda travel, force, pressing: torch.zeros(n, dtype=torch.bool))
            task.observe = lambda: {
                "robot_joint_pos": torch.zeros((n, 1)), "pipette_pose": pose,
                "cabinet_pose": fixture, "tube_axis": torch.tensor([[0., 0., 1.]]).expand(n, -1),
                "tube_opening": torch.zeros((n, 3)), "nozzle": torch.zeros((n, 3)),
                "plunger_travel": torch.zeros(n), "axial_force": torch.zeros(n), "palm_pose": None,
            }
            result = task.update()
            self.assertEqual(result["goal_reached"].tolist(), [True, True, True, False, False])

    def test_lower_stop_boundary_and_independent_predicates(self):
        # The identity-only quaternion shim keeps the test independent of Isaac;
        # task.update itself and its validity/press logic are the real code.
        math = types.ModuleType("isaaclab.utils.math")
        math.quat_apply = lambda q, v: v
        math.quat_apply_inverse = lambda q, v: v
        math.quat_mul = lambda a, b: b
        modules = {name: types.ModuleType(name) for name in ("isaaclab", "isaaclab.utils")}
        modules["isaaclab.utils.math"] = math
        with patch.dict(sys.modules, modules):
            from wetlab_isaaclab.tasks.pipette_task import CabinetPipetteTask
            task = CabinetPipetteTask.__new__(CabinetPipetteTask)
            n = 6
            q = torch.zeros((n, 1))
            q[4, 0] = 2.0  # an unrelated joint-limit violation remains invalid
            limits = torch.tensor([[[-1.0, 1.0]]]).expand(n, -1, -1)
            task.robot = types.SimpleNamespace(data=types.SimpleNamespace(
                joint_pos_limits=types.SimpleNamespace(torch=limits)))
            task.tolerance = torch.tensor([0.01])
            identity = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]).repeat(n, 1)
            task.initial_cabinet = identity.clone()
            task.start_body = identity.clone()
            task.press_offset = torch.zeros((n, 3))
            task.press_started = torch.zeros(n, dtype=torch.bool)
            task.press = types.SimpleNamespace(update=lambda travel, force, pressing: torch.zeros(n, dtype=torch.bool))
            travel = torch.tensor([-0.001001, -0.001, -0.000999, float("nan"), 0.0, 0.016])
            obs = {"robot_joint_pos": q, "pipette_pose": identity.clone(), "cabinet_pose": identity.clone(),
                   "tube_axis": torch.tensor([[0.0, 0.0, 1.0]]).expand(n, -1),
                   "tube_opening": torch.zeros((n, 3)), "nozzle": torch.zeros((n, 3)),
                   "plunger_travel": travel, "axial_force": torch.zeros(n), "palm_pose": None}
            task.observe = lambda: obs
            result = task.update()
            self.assertEqual(result["valid"].tolist(), [False, True, True, False, False, True])
            self.assertFalse(result["success"].any())  # no palm, force or sustained press
            self.assertTrue(result["fixture_stable"].all())


if __name__ == "__main__":
    unittest.main()
