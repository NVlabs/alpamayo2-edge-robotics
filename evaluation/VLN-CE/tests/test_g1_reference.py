# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fixed-reference control without SONIC weights, with one public-model physics test."""

import math
from collections import deque
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest
from vlnce_eval.g1 import executor, physics
from vlnce_eval.g1.physics import SimulatedBody
from vlnce_eval.g1.planner import (
    CONTEXT_FRAMES,
    IDLE,
    SLOW_WALK,
    Command,
    FixedGait,
    Gait,
    SonicPlanner,
    standing_pose,
    yaw_of,
)
from vlnce_eval.runner import cli
from vlnce_eval.runner.adapter import MOVE_FORWARD, TURN_LEFT
from vlnce_eval.runner.extra_measures import EpisodeInfo, GaitFrame
from vlnce_eval.runner.extra_measures.scene_blocked import SceneBlocked


def _blocked_frame(x=0.0, walking=True, contact=True, yaw=0.0):
    pose = np.zeros(36)
    pose[0], pose[3], pose[6] = x, math.cos(yaw / 2), math.sin(yaw / 2)
    return GaitFrame(pose, False, np.array([x, 0.0, 0.0]), walking, contact)


def _reset_blocked(measure, tmp_path):
    measure.reset(
        {"scene_collision_enabled": True, "body_qpos": _blocked_frame().body_pose},
        EpisodeInfo("synthetic", tmp_path / "synthetic.glb", tmp_path),
    )


@pytest.fixture
def blocked(tmp_path):
    measure = SceneBlocked()
    _reset_blocked(measure, tmp_path)
    return measure


@pytest.mark.parametrize("turn_around", [False, True], ids=["push-wall", "turn-away"])
def test_scene_blocked_at_wall(blocked, turn_around):
    for x in np.linspace(0.014, 0.42, 30):
        blocked.gait_frame(_blocked_frame(x))
    if turn_around:
        for yaw in np.linspace(0, math.pi, 60):
            blocked.gait_frame(_blocked_frame(0.42, walking=False, yaw=yaw))
        tail = np.linspace(0.42 - 0.196 / 16, 0.224, 16)
    else:
        tail = np.full(30, 0.42)
    for x in tail:
        blocked.gait_frame(_blocked_frame(x, yaw=math.pi if turn_around else 0.0))
    assert blocked.result() == float(not turn_around)


@pytest.mark.parametrize("advance", [False, True], ids=["wall", "free"])
def test_scene_blocked_across_prediction_waits(blocked, advance):
    x = 0.0
    for walking, count in [(True, 14), (False, 10), (True, 18), (False, 12)] * 4:
        for _ in range(count):
            x += 0.01 if walking and advance else 0.0
            blocked.gait_frame(_blocked_frame(x, walking=walking))
    assert blocked.result() == float(not advance)


@pytest.mark.parametrize("distance,expected", [(0.05999, 1.0), (0.06, 0.0), (0.06001, 0.0)])
def test_scene_blocked_strict_threshold(blocked, distance, expected):
    for _ in range(30):
        blocked.gait_frame(_blocked_frame(distance))
    assert blocked.result() == expected


def test_scene_blocked_requires_recent_contact_at_last_frame(blocked):
    for _ in range(29):
        blocked.gait_frame(_blocked_frame())
    blocked.gait_frame(_blocked_frame(contact=False))
    assert blocked.result() == 0.0
    blocked.gait_frame(_blocked_frame())
    assert blocked.result() == 1.0


def test_scene_blocked_reset_clears_window_and_result(blocked, tmp_path):
    for _ in range(29):
        blocked.gait_frame(_blocked_frame())
    assert blocked.result() == 0.0
    _reset_blocked(blocked, tmp_path)
    blocked.gait_frame(_blocked_frame())
    assert blocked.result() == 0.0
    for _ in range(29):
        blocked.gait_frame(_blocked_frame())
    assert blocked.result() == 1.0
    _reset_blocked(blocked, tmp_path)
    assert blocked.result() == 0.0


class Planner:
    """Advance a reference by a known distance or angle; never load a model."""

    def __init__(self):
        self.distance = 0.1
        self.frames = 15
        self.calls = 0
        self.tracking = lambda: False
        self.contexts = []
        self.commands = []

    def plan(self, context, command):
        assert not self.tracking(), "a prediction must be fully planned before tracking"
        self.calls += 1
        self.contexts.append(context.copy())
        self.commands.append(command)
        pose = context[-1].copy()
        poses = list(context.copy())
        for _ in range(self.frames):
            pose = pose.copy()
            if command.mode == SLOW_WALK:
                pose[:2] += self.distance * np.array(
                    [math.cos(command.heading), math.sin(command.heading)]
                )
            else:
                yaw = yaw_of(pose)
                yaw += np.clip(executor._wrap(command.facing - yaw), -0.1, 0.1)
                pose[3:7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
            poses.append(pose)
        return np.array(poses)


class Body:
    """A body with controlled tracking error and the real reference context manager."""

    def __init__(self):
        self.planner = Planner()
        self._live_gait = Gait(self.planner, 0, 0, 0)
        self._gait = self._live_gait
        self.planner.tracking = lambda: self._gait is not self._live_gait
        self.reference_starts = []
        self.offset = np.zeros(2)
        self.yaw_error = 0.0
        self.pose = standing_pose(0, 0, 0)
        self.planning_history = deque([self.pose.copy() for _ in range(4)], maxlen=4)
        self._past = [self.pose.copy(), self.pose.copy()]
        self.commands = []
        self.tracking_fraction = 1.0
        self.overshoot = 0.0
        self.double_support = True
        self.fall_after = math.inf

    @contextmanager
    def follow_reference(self, reference):
        self.reference_starts.append(reference.pose.copy())
        with SimulatedBody.follow_reference(self, reference):
            yield

    @property
    def fallen(self):
        return len(self.commands) >= self.fall_after

    @property
    def planner_calls(self):
        return self._gait.planner_calls

    def planning_position(self, x, y):
        return x - self.offset[0], y - self.offset[1]

    def reference_feet_down(self, pose):
        return True

    def record_pose(self):
        pose = self.pose.copy()
        pose[:2] -= self.offset
        self.planning_history.append(pose)

    def shift(self, dx, dy):
        self.offset += (dx, dy)
        self.pose[:2] += (dx, dy)

    def step(self, command):
        self.commands.append(command)
        self.pose = self._gait.step(command).copy()
        self.pose[:2] *= self.tracking_fraction
        self.pose[:2] += self.offset
        yaw = yaw_of(self.pose) - self.yaw_error
        self.pose[3:7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        self.pose[0] += self.overshoot
        return self.pose


class Env:
    """Accept motion, or model a wall that accepts none of it."""

    episode_over = False

    def __init__(self, body):
        self.body = body
        self.wall = False
        self.camera_yaw_offset = 0.0

    def agent_pose(self):
        return SimpleNamespace(
            x=float(self.body.pose[0]),
            y=float(self.body.pose[1]),
            yaw=yaw_of(self.body.pose) + self.camera_yaw_offset,
        )

    def try_step(self, feet, x, y):
        return feet if self.wall else np.array([x, 0, -y])

    def place(self, *args):
        return {}


def make_rig():
    body = Body()
    env = Env(body)
    camera = SimpleNamespace(pose=lambda pose: (np.zeros(3), np.eye(3)))
    subject = executor.PhysicsExecutor(lambda *args: body, camera)
    subject._body = body
    return subject, body, env


@pytest.fixture
def rig():
    return make_rig()


def run(rig, moves=None, steps_left=200):
    subject, _, env = rig
    list(subject.execute(env, moves or [[MOVE_FORWARD, 1, 0, 0]], steps_left))
    return subject.report()


def test_reference_completion_does_not_claim_body_arrival(rig):
    subject, body, _ = rig
    body.tracking_fraction = 0.3
    result = run(rig)
    assert result["ended"] == "reference_end"
    assert result["reference_complete"] is True
    assert result["body_distance_to_target_m"] == pytest.approx(0.7, abs=0.04)
    assert result["body_heading_error_rad"] == pytest.approx(0)
    assert result["handoff_double_support"] is True
    assert result["planner_calls"] == body.planner.calls
    assert "reached" not in result
    assert "reference_planner_calls" not in result
    assert body._gait is body._live_gait
    assert subject._frozen.cursor == result["reference_frames"]
    assert result["gait_frames"] == result["reference_frames"]
    assert len(body.commands) == result["reference_frames"]


def test_cruise_reference_does_not_turn_back(rig):
    _, body, _ = rig
    body.planner.distance = 0.01
    body.overshoot = 0.2
    result = run(rig)
    assert result["ended"] == "reference_end"
    assert all(
        command.mode == SLOW_WALK
        and command.heading == 0
        and command.speed == executor.WALK_SPEED_MPS
        for command in body.commands
    )
    assert result["body_distance_to_target_m"] > 0.1
    assert len(body.planner.commands) > 1
    assert all(c.mode == SLOW_WALK and c.speed == 0.40 for c in body.planner.commands)


def test_support_wait_is_bounded_and_not_a_turn(rig):
    _, body, _ = rig
    body.double_support = False
    result = run(rig)
    assert result["support_wait_frames"] == 15
    assert result["gait_frames"] == result["reference_frames"] + 15
    assert result["turn_frames"] == 0
    assert result["handoff_double_support"] is False
    assert result["ended"] == "reference_end"


def test_reference_feet_extension_is_bounded(rig, monkeypatch):
    subject, body, _ = rig
    body.planner.frames = 60
    monkeypatch.setattr(body, "reference_feet_down", lambda pose: False)
    result = run(rig)
    assert result["reference_complete"] is True
    assert result["reference_frames"] == 25
    assert subject._frozen.pose[0] > 1
    assert result["support_wait_frames"] == 0


def test_turn_commands_are_counted_without_the_support_wait(rig):
    _, body, _ = rig
    body.double_support = False
    result = run(rig, [[TURN_LEFT, 0, 0, 0.6]])
    assert result["turn_frames"] == result["reference_frames"]
    assert result["support_wait_frames"] == 15
    assert result["turn_frames"] == sum(c.mode == IDLE for c in body.commands) - 15


@pytest.mark.parametrize("cause", ["fell", "blocked", "step_cap"])
def test_real_termination_cause_is_preserved(rig, cause):
    _, body, env = rig
    steps_left = 200
    if cause == "fell":
        body.fall_after = 1
    elif cause == "blocked":
        env.wall = True
        body.planner.distance = 0.01
    else:
        steps_left = 1
    result = run(rig, steps_left=steps_left)
    assert result["reference_complete"] is True
    assert result["ended"] == cause
    assert result["gait_frames"] < result["reference_frames"]


def test_budget_expiry_stays_timeout_even_when_reference_is_complete(rig, monkeypatch):
    monkeypatch.setattr(executor, "PURSUIT_S", 1 / 30)
    _, body, _ = rig
    body.planner.distance = 1.0
    result = run(rig)
    assert result["reference_complete"] is True
    assert result["ended"] == "timeout"
    assert result["gait_frames"] == 1


def test_reference_context_restores_live_gait_at_current_cursor_after_error(rig):
    _, body, _ = rig
    poses = [standing_pose(x, 0, 0) for x in range(6)]
    reference = FixedGait(poses, [Command(SLOW_WALK, 0.4, 0, 0)] * 5, calls=2)
    body._live_gait.planner_calls = 3
    with pytest.raises(RuntimeError, match="interrupted"):
        with body.follow_reference(reference):
            reference.step(reference.commands[0])
            reference.step(reference.commands[1])
            raise RuntimeError("interrupted")
    assert body._gait is body._live_gait
    np.testing.assert_array_equal(body._live_gait.pose, poses[2])
    assert body.planner_calls == 5
    assert body._live_gait.frames == 2


def test_closing_execution_restores_the_live_gait(rig):
    subject, body, env = rig
    execution = subject.execute(env, [[MOVE_FORWARD, 1, 0, 0]], 200)
    next(execution)
    assert body._gait is subject._frozen
    execution.close()
    assert body._gait is body._live_gait
    np.testing.assert_array_equal(body._live_gait.pose, subject._frozen.pose)
    assert body._live_gait.pose[0] < 0.9


def test_fixed_gait_holds_the_last_pose():
    poses = [standing_pose(0, 0, 0), standing_pose(1, 0, 0)]
    command = Command(SLOW_WALK, 0.4, 0, 0)
    reference = FixedGait(poses, [command], calls=1)
    for _ in range(4):
        np.testing.assert_array_equal(reference.step(command), poses[-1])
    assert reference.cursor == 1
    assert reference.frames == 4


@pytest.mark.parametrize("frames", [0, CONTEXT_FRAMES])
def test_empty_plan_raises_at_the_planner_boundary(rig, frames):
    subject, body, _ = rig
    planner = SonicPlanner.__new__(SonicPlanner)
    planner._session = SimpleNamespace(
        run=lambda *args: (np.zeros((1, 4, 36), dtype=np.float32), np.array([frames]))
    )
    body.planner = planner
    with pytest.raises(ValueError, match="usable poses"):
        list(subject.execute(rig[2], [[MOVE_FORWARD, 1, 0, 0]], 200))


@pytest.mark.parametrize("physics", [False, True])
def test_both_g1_modes_record_the_walking_speed(physics, monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "file_sha256", lambda path: "synthetic-test-input")
    monkeypatch.setattr(cli, "sonic_weights", lambda physics: ())
    args = SimpleNamespace(physics=physics, scene_collision=False, sonic_weights=tmp_path)
    record = cli.g1_record(args)
    assert record["walk_speed_mps"] == 0.40
    if physics:
        assert record["physics"] is not None
        assert record["support_wait_s"] == 0.5
        assert record["reference_foot_height_m"] == 0.02
        assert record["follow"] == (
            "track one fixed SONIC reference per prediction; hand off at double support"
        )
    else:
        assert record["physics"] is None
        assert "support_wait_s" not in record
        assert "reference_foot_height_m" not in record


def test_second_prediction_starts_from_recorded_body_history(rig):
    subject, body, _ = rig
    body.tracking_fraction = 0.3
    run(rig)
    actual = body.pose.copy()
    history = np.array(body.planning_history, dtype=np.float32)
    old_reference = subject._frozen.pose.copy()
    assert np.linalg.norm(actual[:2] - old_reference[:2]) > 0.5
    first_call = body.planner.calls
    run(rig)
    assert len(body.reference_starts) == 2
    np.testing.assert_array_equal(body.planner.contexts[first_call], history)
    np.testing.assert_array_equal(body.reference_starts[1], actual)


@pytest.mark.parametrize("error", [-0.2, 0.2])
def test_heading_error_reports_the_body_lag_with_its_sign(rig, error):
    _, body, _ = rig
    body.yaw_error = error
    report = run(rig, [[TURN_LEFT, 0, 0, 0.6]])
    # The reference can finish while the body is short or past it by a known angle.
    assert report["body_heading_error_rad"] == pytest.approx(error, abs=0.06)


def test_rotated_endpoint_and_scene_offset_are_reported_in_world_coordinates(rig):
    subject, body, _ = rig
    body.offset[:] = [0.4, -0.2]
    body.pose = standing_pose(3, -2, math.pi / 2)
    context = body.pose.copy()
    context[:2] -= body.offset
    body.planning_history = deque([context.copy() for _ in range(4)], maxlen=4)
    subject._feet = np.array([3.0, 0.0, 2.0])
    subject._recorded = (3.0, -2.0, math.pi / 2)
    report = run(rig, [[MOVE_FORWARD, 0.8, 0.2, 0]])
    expected_end = np.array([2.8, -1.2])
    expected_distance = np.linalg.norm(expected_end - body.pose[:2])
    assert report["body_distance_to_target_m"] == pytest.approx(expected_distance, abs=1e-7)
    assert expected_distance < 0.08
    assert report["body_heading_error_rad"] == pytest.approx(math.atan2(0.2, 0.8), abs=1e-6)


def test_zero_length_forward_keeps_the_anchor_heading(rig):
    subject, body, _ = rig
    body.pose = standing_pose(0, 0, 0.7)
    body.planning_history = deque([body.pose.copy() for _ in range(4)], maxlen=4)
    subject._recorded = (0.0, 0.0, 0.7)
    report = run(rig, [[MOVE_FORWARD, 0, 0, 0]])
    assert report["gait_frames"] == 0
    assert report["body_heading_error_rad"] == pytest.approx(0, abs=1e-7)


def test_unfinished_reference_times_out_without_a_support_wait(rig, monkeypatch):
    monkeypatch.setattr(executor, "PURSUIT_S", 0.5)
    _, body, _ = rig
    body.planner.distance = 0.01
    body.double_support = False
    report = run(rig)
    assert report["reference_complete"] is False
    assert report["ended"] == "timeout"
    assert report["gait_frames"] == 15
    assert report["support_wait_frames"] == 0


def test_context_only_stub_plan_raises_instead_of_retrying(rig, monkeypatch):
    _, body, _ = rig
    calls = []

    def context_only(context, command):
        assert not calls, "an empty continuation must not be retried"
        calls.append(command)
        return context.copy()

    monkeypatch.setattr(body.planner, "plan", context_only)
    with pytest.raises(ValueError, match="no new reference frames"):
        run(rig)
    assert len(calls) == 1


def test_error_before_base_report_preserves_pose_exception(rig, monkeypatch):
    _, _, env = rig
    run(rig)
    agent_pose = env.agent_pose
    calls = 0

    def fail_in_base():
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("pose failure")
        return agent_pose()

    monkeypatch.setattr(env, "agent_pose", fail_in_base)
    with pytest.raises(RuntimeError, match="pose failure"):
        run(rig)


def test_reference_extension_stops_at_the_first_supported_pose(rig, monkeypatch):
    _, body, _ = rig
    body.planner.frames = 60
    monkeypatch.setattr(body, "reference_feet_down", lambda pose: pose[0] >= 1.05)
    report = run(rig)
    assert report["reference_frames"] == 11
    assert report["support_wait_frames"] == 0


def test_real_body_reference_state_without_sonic_weights(monkeypatch):
    """Requires the SONIC source tree and its public G1 model, but not SONIC weights."""
    pytest.importorskip("mujoco")
    if not cli.G1_MODEL.is_file():
        pytest.skip(
            "SONIC source tree with its public G1 XML is required; weights are not required"
        )
    monkeypatch.setattr(physics, "SETTLE_S", 0.0)

    class Tracker:
        def reset(self):
            self.references = []

        def targets(self, qpos, qvel, reference, velocity):
            self.references.append(reference.copy())
            return standing_pose(0, 0, 0)[7:]

    tracker = Tracker()
    body = SimulatedBody(Planner(), tracker, physics.load_model(cli.G1_MODEL), 0, 0, 0)
    grounded = body.pose.copy()
    assert body.double_support
    assert body.reference_feet_down(grounded)
    raised = grounded.copy()
    raised[2] += 1.0
    assert not body.reference_feet_down(raised)
    command = Command(SLOW_WALK, 0.4, 0, 0)
    poses = [grounded.copy() for _ in range(3)]
    poses[1][0] += 0.02
    poses[2][0] += 0.04
    with body.follow_reference(FixedGait(poses, [command] * 2, calls=0)):
        for _ in range(2):
            body.step(command)
            body.record_pose()
    body.shift(0.2, -0.1)
    current = body.pose
    internal_xy = body.planning_position(float(current[0]), float(current[1]))
    np.testing.assert_allclose(np.array(internal_xy), current[:2] - [0.2, -0.1])
    body.record_pose()
    internal = current.copy()
    internal[:2] = internal_xy
    np.testing.assert_array_equal(body.planning_history[-1], internal)
    history = list(body.planning_history)
    poses = [internal.copy(), internal.copy()]
    poses[1][0] += 0.01
    calls_before = len(tracker.references)
    with body.follow_reference(FixedGait(poses, [command], calls=0)):
        body.step(command)
        np.testing.assert_array_equal(body._past[0], history[-2])
    # After two gait frames the next tick starts 40 ms behind the new reference.
    expected_xy = 0.2 * history[-2][:2] + 0.8 * internal[:2]
    np.testing.assert_allclose(tracker.references[calls_before][0, :2], expected_xy, atol=1e-8)
    assert body._gait is body._live_gait
