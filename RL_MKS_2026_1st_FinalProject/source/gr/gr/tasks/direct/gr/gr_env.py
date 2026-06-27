# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations
import torch
import torch.nn.functional as F
from collections.abc import Sequence

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import DirectRLEnv
from isaaclab.markers import VisualizationMarkers
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils.math import axis_angle_from_quat, quat_conjugate, quat_mul, quat_apply, saturate, matrix_from_quat, quat_from_matrix
from .gr_env_cfg import GrEnvCfg, OBSERVATION_DIMS, REWARD_MODE_IDS
from pxr import Usd, UsdPhysics
import omni.usd

def _configure_observation_space(cfg: GrEnvCfg) -> None:
    obs_mode = getattr(cfg, "obs_mode", "current")
    if obs_mode not in OBSERVATION_DIMS:
        raise ValueError(f"Unknown obs_mode '{obs_mode}'. Valid modes: {sorted(OBSERVATION_DIMS)}")
    cfg.observation_space = OBSERVATION_DIMS[obs_mode]

class GrEnv(DirectRLEnv):
    cfg: GrEnvCfg

    def __init__(self, cfg: GrEnvCfg, render_mode: str | None = None, **kwargs):
        cfg.resolve_sequence_config()
        print(
            f"[INFO]: Sequence config: name={cfg.sequence_name or 'default'} "
            f"seq_ref_path={cfg.seq_ref_path} obj_path={cfg.obj_path} "
            f"episode_length={cfg.episode_length}"
        )
        _configure_observation_space(cfg)
        super().__init__(cfg, render_mode, **kwargs)

        self.inputs = torch.load(cfg.seq_ref_path, map_location="cpu")

        self.num_hand_dof = self.hand.num_joints

        self.num_kpts = len(self.cfg.MANO_kpts)
        self.termination = not self.cfg.play
        self.play = self.cfg.play
        self.reward_mode_id = REWARD_MODE_IDS[self.cfg.reward_mode]
        self.time_out = torch.zeros((self.num_envs, ), device=self.device).bool()
        self.episode_length = self.cfg.episode_length

        # list of joints, hand_bodies, fingertip_bodies, root, rigid bodies
        self.actuated_dof_indices = list()
        self.root_body = list()
        self.hand_bodies = list()
        self.hand_body_names = list()
        self.fingertip_bodies = list()

        for joint_name in self.cfg.actuated_joint_names:
            self.actuated_dof_indices.append(self.hand.joint_names.index(joint_name))
        for i in range(len(self.hand.data.body_names)):
            if self.hand.data.body_names[i] != 'robot0_hand_mount':
                self.hand_body_names.append(self.hand.data.body_names[i])
                self.hand_bodies.append(i)
                if self.hand.data.body_names[i] == 'robot0_palm':
                    self.root_body.append(i)
        for body_name in self.cfg.fingertip_body_names:
            self.fingertip_bodies.append(self.hand_body_names.index(body_name))

        # num of joints, hand_bodies, fingertip_bodies, rigid bodies
        self.num_actuated_dof = len(self.actuated_dof_indices)
        self.num_hand_bodies = len(self.hand_bodies)
        self.num_fingertips = len(self.fingertip_bodies)

        # ref parameters
        self.hand_pos_ref = torch.zeros((self.num_envs, 3), device=self.device)
        self.hand_rot_ref = torch.zeros((self.num_envs, 4), device=self.device)
        self.hand_dof_ref = torch.zeros((self.num_envs, self.num_hand_dof), device=self.device)
        self.obj_pos_ref = torch.zeros((self.num_envs, 3), device=self.device)
        self.obj_rot_ref = torch.zeros((self.num_envs, 4), device=self.device)
        self.hand_rot_ref[:,0] = 1.0
        self.obj_rot_ref[:,0] = 1.0

        # object parameters
        self.obj_pos = torch.zeros((self.num_envs, 3), device=self.device)
        self.obj_rot = torch.zeros((self.num_envs, 4), device=self.device)
        self.obj_linvel = torch.zeros((self.num_envs, 3), device=self.device)
        self.obj_angvel = torch.zeros((self.num_envs, 3), device=self.device)
        self.obj_pos_reset = torch.zeros((self.num_envs, 3), device=self.device)
        self.obj_rot_reset = torch.zeros((self.num_envs, 4), device=self.device)
        self.obj_rot_reset[:,0] = 1.0

        # hand parameters
        self.hand_pos = torch.zeros((self.num_envs, 3), device=self.device)
        self.hand_rot = torch.zeros((self.num_envs, 4), device=self.device)
        self.hand_linvel = torch.zeros((self.num_envs, 3), device=self.device)
        self.hand_angvel = torch.zeros((self.num_envs, 3), device=self.device)
        self.hand_pos_reset = torch.zeros((self.num_envs, 3), device=self.device)
        self.hand_rot_reset = torch.zeros((self.num_envs, 4), device=self.device)
        self.hand_rot_reset[:,0] = 1.0
        self.hand_dof_pos_reset = torch.zeros((self.num_envs, self.num_hand_dof), device=self.device)
        self.hand_dof_pos = torch.zeros((self.num_envs, self.num_hand_dof), device=self.device)
        self.hand_dof_vel = torch.zeros((self.num_envs, self.num_hand_dof), device=self.device)

        self.hand_bodies_pos = torch.zeros((self.num_envs,self.num_hand_bodies,3), device=self.device)
        self.hand_bodies_rot = torch.zeros((self.num_envs,self.num_hand_bodies,4), device=self.device)
        self.hand_bodies_linvel = torch.zeros((self.num_envs,self.num_hand_bodies,3), device=self.device)
        self.hand_bodies_angvel = torch.zeros((self.num_envs,self.num_hand_bodies,3), device=self.device)

        self.hand_kpts_pos = torch.zeros((self.num_envs, self.num_kpts, 3), device=self.device)

        # fingertip parameters
        self.fingertip_pos = torch.zeros((self.num_envs,self.num_fingertips,3), device=self.device)
        self.fingertip_normal = torch.zeros((self.num_envs,self.num_fingertips,3), device=self.device)
        self.fingertip_normal[:, 1:, 1] = -1
        self.fingertip_normal[:, 0, 0] = -1
        self.fingertip_rot = torch.zeros((self.num_envs,self.num_fingertips,4), device=self.device)
        self.fingertip_linvel = torch.zeros((self.num_envs,self.num_fingertips,3), device=self.device)
        self.fingertip_angvel = torch.zeros((self.num_envs,self.num_fingertips,3), device=self.device)

        # body to keypoints
        self.fingertip_offset = torch.zeros((self.num_envs,self.num_fingertips,3), device=self.device)
        self.fingertip_offset[:, 0, :] = torch.tensor([-0.0085, 0.0, 0.02], device=self.device)
        self.fingertip_offset[:, 1, :] = torch.tensor([0.0, -0.006, 0.0175], device=self.device)
        self.fingertip_offset[:, 2, :] = torch.tensor([0.0, -0.006, 0.0175], device=self.device)
        self.fingertip_offset[:, 3, :] = torch.tensor([0.0, -0.006, 0.0175], device=self.device)
        self.fingertip_offset[:, 4, :] = torch.tensor([0.0, -0.006, 0.0175], device=self.device)

        # fingertip force
        self.fingertip_contact_forces = torch.zeros((self.num_envs, self.num_fingertips,3), device=self.device)
        self.fingertip_contact_forces_buf = torch.zeros((self.num_envs, 3, self.num_fingertips), device=self.device)

        # joint limits
        joint_pos_limits = self.hand.root_physx_view.get_dof_limits().to(self.device)
        self.hand_dof_lower_limits = joint_pos_limits[..., 0]
        self.hand_dof_upper_limits = joint_pos_limits[..., 1]

        # delta
        self.delta_obj_pos = torch.zeros((self.num_envs, 3), device=self.device)
        self.delta_fingertip_pos = torch.zeros((self.num_envs, self.num_fingertips), device=self.device)
        self.fingertip_obj_rel = torch.zeros((self.num_envs, self.num_fingertips, 3), device=self.device)
        self.obj_fingertip_pos_ref_offset = torch.zeros((self.num_envs, self.num_fingertips, 3), device=self.device)
        self.delta_fingertip_obj_rel = torch.zeros((self.num_envs, self.num_fingertips, 3), device=self.device)
        self.demo_contact_w = torch.zeros((self.num_envs, self.num_fingertips), device=self.device)

        # delta_value
        self.delta_obj_pos_value = torch.zeros((self.num_envs, ), device=self.device)

        # frame idx
        self.start_frame_idx = torch.zeros(self.num_envs, dtype=torch.int, device=self.device)
        self.sampled_frame_idx = torch.zeros(self.num_envs, dtype=torch.int, device=self.device)

        # buffers for dof actions
        self.prev_dof_actions = torch.zeros((self.num_envs, self.num_hand_dof), dtype=torch.float, device=self.device)
        self.cur_dof_actions = torch.zeros((self.num_envs, self.num_hand_dof), dtype=torch.float, device=self.device)
        # buffers for external force and torque
        self.prev_forces = torch.zeros((self.num_envs, 3), dtype=torch.float, device=self.device)
        self.prev_torques = torch.zeros((self.num_envs, 3), dtype=torch.float, device=self.device)
        # track goal resets
        self.hand_far_apart = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.obj_far_apart = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.early_terminate = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # markers
        self.goal_markers = VisualizationMarkers(self.cfg.goal_marker_cfg)
        self.debug_markers = VisualizationMarkers(self.cfg.debug_marker_cfg)

        # separate reward logging
        self.logs_dict = dict()

        # track successes
        self.successes = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.consecutive_successes = torch.zeros(1, dtype=torch.float, device=self.device)

        # global action
        self.is_global = True

        self._setup_data()
        self._setup_rsi_sampling()

    def _setup_data(self):
        # Provided code. Do not modify.
        obj_bottom_offset = self.inputs['obj_bottom_offset'].to(self.device)
        obj_reset_pos = torch.zeros((1,3), dtype=torch.float, device=self.device)
        obj_reset_pos[0][2] = self.cfg.table_upper_z + obj_bottom_offset - 0.001
        obj_trans = self.inputs['obj_trans'].to(self.device)
        obj_rot = self.inputs['obj_rot'].to(self.device)
        obj_rot = quat_from_matrix(obj_rot)
        to_center_pos = (- obj_trans[0:1] + obj_reset_pos)

        self.obj_rot_reset[:] = obj_rot[0]
        self.obj_rot_seq = obj_rot
        self.obj_pos_seq = obj_trans + to_center_pos
        self.obj_linvel_seq = self.inputs['obj_vel'].to(self.device)
        self.obj_angvel_seq = self.inputs['obj_angvel'].to(self.device)
        self.obj_linvel_value_seq = torch.norm(self.obj_linvel_seq, p=2, dim=-1)
        self.obj_angvel_value_seq = torch.norm(self.obj_angvel_seq, p=2, dim=-1)

        mano_kpts_pos_seq = self.inputs["mano_kpts"][:, self.cfg.MANO_kpts].to(self.device)
        self.mano_kpts_pos_seq = mano_kpts_pos_seq + to_center_pos.unsqueeze(1)
        self.fingertip_pos_seq = self.mano_kpts_pos_seq[:, self.cfg.MANO_fingertips]

        self.obj_kpts_pos_seq_offset =  self.mano_kpts_pos_seq - self.obj_pos_seq.unsqueeze(1)
        self.obj_fingertip_pos_seq_offset = self.obj_kpts_pos_seq_offset[:, self.cfg.MANO_fingertips]

        # Demo-driven contact schedule: per-finger weight is 1 when the demo fingertip is at its
        # closest approach to the object (= grasping) and decays as it moves away. Auto-calibrates
        # per finger and per sequence, so no hand-coded finger assumptions (R13).
        ref_fingertip_obj_dist_seq = torch.norm(self.obj_fingertip_pos_seq_offset, dim=-1)  # (T, 5)
        proximity_w_seq = torch.exp(
            -25.0 * (ref_fingertip_obj_dist_seq - ref_fingertip_obj_dist_seq.min(dim=0, keepdim=True).values)
        )
        # Physical contact evidence gate: the object only moves while the demo hand holds it,
        # so contact weights are active only inside the demo's manipulation interval
        # (first object motion .. last object motion). Prevents rewarding "near but not touching"
        # frames without an absolute distance threshold (which would zero out sequences grasped
        # far from the object origin, e.g. sequence2).
        moving = (self.obj_linvel_value_seq > 0.05) | (self.obj_angvel_value_seq > 0.5)
        motion_gate = torch.zeros_like(ref_fingertip_obj_dist_seq[:, 0])
        if bool(moving.any()):
            first_move = int(moving.to(torch.int8).argmax())
            last_move = int(moving.shape[0] - 1 - moving.flip(0).to(torch.int8).argmax())
            motion_gate[first_move : last_move + 1] = 1.0
        self.demo_contact_w_seq = proximity_w_seq * motion_gate.unsqueeze(-1)

        # Use fingertip contact patches as MANO fingertip keypoints.
        seq_len = self.obj_pos_seq.shape[0]

        self.hand_dof_seq = torch.zeros((seq_len, self.num_hand_dof), device=self.device)
        self.hand_dof_pos_reset[:] = self.hand_dof_seq[0]
        self.hand_rot_reset[:] = self.inputs['R_init'].to(self.device)
        self.hand_pos_reset[:] = (self.inputs['t_init']).to(self.device) + to_center_pos[0]
        # Lift the hand slightly to avoid initial floor contact.
        self.hand_pos_reset[:,2] = self.hand_pos_reset[:,2] + 0.01

        wrist = self.mano_kpts_pos_seq[:, 0]
        index_base = self.mano_kpts_pos_seq[:, 5]
        ring_base = self.mano_kpts_pos_seq[:, 13]
        palm_x = F.normalize(index_base - wrist, dim=-1)
        palm_tmp = F.normalize(ring_base - wrist, dim=-1)
        palm_z = F.normalize(torch.cross(palm_x, palm_tmp, dim=-1), dim=-1)
        palm_y = F.normalize(torch.cross(palm_z, palm_x, dim=-1), dim=-1)
        self.mano_palm_rot_seq = torch.stack((palm_x, palm_y, palm_z), dim=-1)

        palm_rot0 = self.mano_palm_rot_seq[0]
        hand_pos0 = self.hand_pos_reset[0].clone()
        hand_rot0 = self.hand_rot_reset[0].clone()
        hand_rot0_mat = matrix_from_quat(hand_rot0.unsqueeze(0))[0]
        root_offset_local = palm_rot0.transpose(0, 1).matmul(hand_pos0 - wrist[0])

        palm_delta = torch.matmul(self.mano_palm_rot_seq, palm_rot0.transpose(0, 1))
        self.hand_pos_seq = wrist + torch.matmul(self.mano_palm_rot_seq, root_offset_local)
        self.hand_rot_seq = quat_from_matrix(torch.matmul(palm_delta, hand_rot0_mat.unsqueeze(0).expand(seq_len, -1, -1)))

    def _setup_rsi_sampling(self):
        self.rsi_mode = getattr(self.cfg, "rsi_mode", "none")
        valid_modes = ("none", "uniform", "contact", "adaptive")
        if self.rsi_mode not in valid_modes:
            raise ValueError(f"Unknown rsi_mode '{self.rsi_mode}'. Valid modes: {valid_modes}")

        seq_len = int(self.obj_pos_seq.shape[0])
        min_frame = max(0, int(getattr(self.cfg, "rsi_min_frame", 0)))
        max_cfg = int(getattr(self.cfg, "rsi_max_frame", -1))
        min_remaining = max(1, int(getattr(self.cfg, "rsi_min_remaining_frames", 1)))
        default_max = max(min_frame, seq_len - min_remaining - 1)
        max_frame = default_max if max_cfg < 0 else min(max_cfg, default_max)
        max_frame = max(min_frame, max_frame)

        self.rsi_valid_frames = torch.zeros(seq_len, dtype=torch.bool, device=self.device)
        self.rsi_valid_frames[min_frame : max_frame + 1] = True

        ref_fingertip_obj_dist_seq = torch.norm(self.obj_fingertip_pos_seq_offset, dim=-1)
        nearest_dist = ref_fingertip_obj_dist_seq.min(dim=-1).values
        contact_like = torch.exp(
            -float(getattr(self.cfg, "rsi_contact_temperature", 20.0))
            * (nearest_dist - nearest_dist.min())
        )
        demo_contact_like = torch.clamp(self.demo_contact_w_seq.sum(dim=-1), min=0.0, max=1.0)
        base_weights = (0.55 * contact_like + 0.45 * demo_contact_like + 1.0e-4) * self.rsi_valid_frames.float()
        if float(base_weights.sum()) <= 0.0:
            base_weights = self.rsi_valid_frames.float()
        self.rsi_base_weights = base_weights / torch.clamp(base_weights.sum(), min=1.0e-6)
        self.rsi_adaptive_scores = torch.ones(seq_len, dtype=torch.float, device=self.device)
        self.rsi_enabled = (not self.play) and self.rsi_mode != "none"

        top_k = min(5, seq_len)
        top_frames = torch.topk(self.rsi_base_weights, k=top_k).indices.detach().cpu().tolist()
        print(
            f"[INFO]: RSI mode={self.rsi_mode} enabled={self.rsi_enabled} "
            f"frame_range=[{min_frame},{max_frame}] top_frames={top_frames}"
        )

    def _sample_rsi_frames(self, env_ids):
        num_resets = len(env_ids)
        if not self.rsi_enabled:
            return torch.zeros(num_resets, dtype=torch.int, device=self.device)

        valid_weights = self.rsi_valid_frames.float()
        if self.rsi_mode == "uniform":
            weights = valid_weights / torch.clamp(valid_weights.sum(), min=1.0e-6)
        elif self.rsi_mode == "contact":
            weights = self.rsi_base_weights
        else:
            adaptive_weights = self.rsi_base_weights * self.rsi_adaptive_scores
            adaptive_weights = adaptive_weights / torch.clamp(adaptive_weights.sum(), min=1.0e-6)
            uniform_weights = valid_weights / torch.clamp(valid_weights.sum(), min=1.0e-6)
            uniform_ratio = min(max(float(getattr(self.cfg, "adaptive_uniform_ratio", 0.1)), 0.0), 1.0)
            weights = (1.0 - uniform_ratio) * adaptive_weights + uniform_ratio * uniform_weights

        return torch.multinomial(weights, num_resets, replacement=True).to(torch.int)

    def _update_adaptive_sampling(self, env_ids):
        if not self.rsi_enabled or self.rsi_mode != "adaptive" or len(env_ids) == 0:
            return

        sampled_frames = self.sampled_frame_idx[env_ids].long()
        valid = self.rsi_valid_frames[sampled_frames]
        if not bool(valid.any()):
            return

        sampled_frames = sampled_frames[valid]
        force = self.fingertip_contact_forces_buf[env_ids][:, 1][valid]
        sensitive_contact = torch.clamp(force / 0.05, min=0.0, max=1.0)
        pinch_contact = torch.clamp(
            0.7 * sensitive_contact[:, 0] * sensitive_contact[:, 1]
            + 0.3 * sensitive_contact[:, 0] * sensitive_contact[:, 2],
            min=0.0,
            max=1.0,
        )
        demo_need = torch.clamp(self.demo_contact_w[env_ids].sum(dim=-1), min=0.0, max=1.0)[valid]
        failure = torch.clamp((1.0 - pinch_contact) * (0.5 + 0.5 * demo_need), min=0.0, max=1.0)
        target_score = 1.0 + failure
        alpha = min(max(float(getattr(self.cfg, "adaptive_alpha", 0.001)), 0.0), 1.0)
        old_score = self.rsi_adaptive_scores[sampled_frames]
        self.rsi_adaptive_scores[sampled_frames] = torch.clamp(
            (1.0 - alpha) * old_score + alpha * target_score,
            min=0.25,
            max=3.0,
        )

    def _setup_scene(self):
        # Provided code. Do not modify.

        # add hand, object
        self.hand = Articulation(self.cfg.robot_cfg)
        self.object = RigidObject(self.cfg.object_cfg)
        self.table = RigidObject(self.cfg.table_cfg)

        # add ground plane
        spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg())

        # add articulation to scene
        self.scene.articulations["robot"] = self.hand
        self.scene.rigid_objects["object"] = self.object
        self.scene.rigid_objects["table"] = self.table

        self.contact_sensors = [
            self.scene.sensors[f"contact_sensor_{body}"]
            for body in self.cfg.fingertip_body_names
        ]

        # add lights
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

        # collision group
        stage = omni.usd.get_context().get_stage()
        collisionGroupPaths = [
            "/World/collisionGroup0",
            "/World/collisionGroup1",
            "/World/collisionGroup2",
        ]
        collisionGroupIncludesRel = [None] * 3
        collisionGroupFilteredRels = [None] * 3

        for i in range(3):
            collisionGroup = UsdPhysics.CollisionGroup.Define(stage, collisionGroupPaths[i])
            collisionGroupPrim = collisionGroup.GetPrim()
            collectionAPI = Usd.CollectionAPI.Apply(
                collisionGroupPrim,
                UsdPhysics.Tokens.colliders
            )
            collisionGroupIncludesRel[i] = collectionAPI.CreateIncludesRel()
            collisionGroupFilteredRels[i] = collisionGroup.CreateFilteredGroupsRel()

        for i in range(self.num_envs):
            collisionGroupIncludesRel[0].AddTarget(f"/World/envs/env_{i}/Robot")
            collisionGroupIncludesRel[1].AddTarget(f"/World/envs/env_{i}/Object")
            collisionGroupIncludesRel[2].AddTarget(f"/World/envs/env_{i}/table")

        collisionGroupFilteredRels[1].AddTarget(collisionGroupPaths[1])
        collisionGroupFilteredRels[2].AddTarget(collisionGroupPaths[2])

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        # Provided code. Do not modify.
        self.actions = actions.clone()

    def _apply_action(self) -> None:
        # Provided code. Do not modify.
        pos_offset = self.actions[:, 0:3]
        rot_offset = self.actions[:, 3:9]
        finger_actions = self.actions[:, 9:]

        R_offset= rotation_6d_to_matrix(rot_offset)

        # Convert actions into forces and torques
        forces = pos_offset * self.cfg.action_dt * self.cfg.K_pos
        torques = matrix_to_axis_angle(R_offset) * self.cfg.action_dt * self.cfg.K_rot
        forces = (1.0 - self.cfg.global_moving_average) * self.prev_forces + self.cfg.global_moving_average * forces
        torques = (1.0 - self.cfg.global_moving_average) * self.prev_torques + self.cfg.global_moving_average * torques
        with torch.no_grad():
            self.prev_forces = forces.detach().clone()
            self.prev_torques = torques.detach().clone()
        full_forces = torch.zeros((self.num_envs, self.hand.num_bodies, 3), device=self.device)
        full_torques = torch.zeros((self.num_envs, self.hand.num_bodies, 3), device=self.device)

        # Apply forces and torques only on the root(palm)
        full_forces[:, self.root_body[0], :] = forces
        full_torques[:, self.root_body[0], :] = torques
        self.hand.set_external_force_and_torque(
            full_forces,
            full_torques,
            is_global=True,
        )

        # Scale DoF and Smooth finger actions
        self.cur_dof_actions[:, self.actuated_dof_indices] = scale(
            finger_actions,
            self.hand_dof_lower_limits[:, self.actuated_dof_indices],
            self.hand_dof_upper_limits[:, self.actuated_dof_indices],
        )

        self.cur_dof_actions[:, self.actuated_dof_indices] = (
            self.cfg.act_moving_average * self.cur_dof_actions[:, self.actuated_dof_indices]
            + (1.0 - self.cfg.act_moving_average) * self.prev_dof_actions[:, self.actuated_dof_indices]
        )

        self.cur_dof_actions[:, self.actuated_dof_indices] = saturate(
            self.cur_dof_actions[:, self.actuated_dof_indices],
            self.hand_dof_lower_limits[:, self.actuated_dof_indices],
            self.hand_dof_upper_limits[:, self.actuated_dof_indices],
        )

        self.prev_dof_actions[:, self.actuated_dof_indices] = self.cur_dof_actions[:, self.actuated_dof_indices]
        # Position control for fingers
        self.hand.set_joint_position_target(
            self.cur_dof_actions[:, self.actuated_dof_indices],
            joint_ids=self.actuated_dof_indices
        )

    def _get_observations(self) -> dict:
        # Provided code. Do not modify.
        obs = self.compute_full_observations()
        observations = {"policy": obs}
        return observations

    def _get_rewards(self) -> torch.Tensor:
        reward_phase = self.episode_length_buf.float() / max(self.cfg.episode_length - 1, 1)
        (
            total_reward,
            logs_dict,
        ) = compute_rewards(
            reward_phase,
            self.delta_obj_pos_value,
            self.hand_kpts_pos,
            self.mano_kpts_pos_ref,
            self.obj_pos,
            self.obj_pos_ref,
            float(self.obj_pos_seq[0, 2].item()),
            self.obj_rot,
            self.obj_rot_ref,
            self.fingertip_obj_rel,
            self.obj_fingertip_pos_ref_offset,
            self.delta_fingertip_obj_rel,
            self.fingertip_contact_forces_buf[:, 0],
            self.demo_contact_w,
        )

        for key, value in logs_dict.items():
            if key not in self.logs_dict:
                self.logs_dict[key] = value.detach()
            else:
                self.logs_dict[key] += value.detach()

        if "log" not in self.extras:
            self.extras["log"] = dict()

        return total_reward

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self._compute_intermediate_values()
        if int(getattr(self.cfg, "kinematic_curriculum_steps", 0)) > 0:
            self._curric_step = getattr(self, "_curric_step", 0) + 1

        self.time_out = self.episode_length_buf >= self.max_episode_length - 1

        early_terminate = self.early_terminate if self.termination else torch.zeros_like(self.early_terminate, device=self.device)
        return early_terminate, self.time_out

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.hand._ALL_INDICES

        self._update_adaptive_sampling(env_ids)
        # resets articulation and rigid body attributes
        super()._reset_idx(env_ids)

        sampled_frames = self._sample_rsi_frames(env_ids)
        self.start_frame_idx[env_ids] = sampled_frames
        self.sampled_frame_idx[env_ids] = sampled_frames
        self.episode_length_buf[env_ids] = sampled_frames.to(self.episode_length_buf.dtype)

        # Reset object
        self._reset_object(env_ids)
        # Reset hand
        self._reset_hand(env_ids)

        if "log" not in self.extras:
            self.extras["log"] = {}
        for key, value in self.logs_dict.items():
            self.extras["log"][key] = value.mean()
        if self.rsi_enabled:
            self.extras["log"]["rsi/start_frame"] = self.sampled_frame_idx[env_ids].float().mean()
            self.extras["log"]["rsi/adaptive_score"] = self.rsi_adaptive_scores[self.sampled_frame_idx[env_ids].long()].mean()
            self.extras["log"]["rsi/wrist_enabled"] = torch.tensor(float(getattr(self.cfg, "wrist_rsi", False)), device=self.device)
            self.extras["log"]["rsi/object_sync"] = torch.tensor(float(getattr(self.cfg, "rsi_reset_object", False)), device=self.device)
        self.logs_dict = dict()

        # --- S3 kinematic-object curriculum: sample per-env rail flag (prob decays over training) ---
        if int(getattr(self.cfg, "kinematic_curriculum_steps", 0)) > 0:
            if getattr(self, "curriculum_active", None) is None:
                self.curriculum_active = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            if getattr(self, "_curric_step", None) is None:
                self._curric_step = 0
            p = max(0.0, 1.0 - self._curric_step / float(self.cfg.kinematic_curriculum_steps))
            self.curriculum_active[env_ids] = torch.rand(len(env_ids), device=self.device) < p

        self.successes[env_ids] = 0
        self._compute_intermediate_values()

    def _set_object_state(self, pos, rot, env_ids, vel=None):
        default_states = self.object.data.default_root_state[env_ids].clone()
        default_states[:, :3] = pos + self.scene.env_origins[env_ids]
        default_states[:, 3:7] = rot

        if vel is not None:
            default_states[:, 7:13] = vel

        self.object.write_root_state_to_sim(default_states, env_ids=env_ids)

        self.obj_pos[env_ids] = self.obj_pos_reset[env_ids]
        self.obj_rot[env_ids] = self.obj_rot_reset[env_ids]

    def _reset_object(self, env_ids):
        if self.rsi_enabled and bool(getattr(self.cfg, "rsi_reset_object", False)):
            reset_frames = self.sampled_frame_idx[env_ids].long()
        else:
            reset_frames = torch.zeros(len(env_ids), dtype=torch.long, device=self.device)
        self.obj_pos_reset[env_ids] = self.obj_pos_seq[reset_frames]
        self.obj_rot_reset[env_ids] = self.obj_rot_seq[reset_frames]
        self._set_object_state(self.obj_pos_reset[env_ids], self.obj_rot_reset[env_ids], env_ids)

    def _set_hand_state(self, pos, rot, dof_pos, dof_vel, root_vel, dof_target, ext_force, ext_torque, env_ids):
        hand_default_state = self.hand.data.default_root_state.clone()
        hand_default_state[env_ids, 0:3] = pos + self.scene.env_origins[env_ids]
        hand_default_state[env_ids, 3:7] = rot
        hand_default_state[env_ids, 7:13] = root_vel

        self.hand.write_root_pose_to_sim(hand_default_state[env_ids, :7], env_ids=env_ids)
        self.hand.write_root_velocity_to_sim(hand_default_state[env_ids, 7:13], env_ids=env_ids)
        self.hand.write_joint_state_to_sim(dof_pos, dof_vel, env_ids=env_ids)
        self.hand.set_joint_position_target(dof_target[:, self.actuated_dof_indices], self.actuated_dof_indices, env_ids=env_ids)
        self.hand.set_external_force_and_torque(ext_force, ext_torque, env_ids=env_ids, is_global=self.is_global)

        self.prev_dof_actions[env_ids] = dof_target.clone()
        self.cur_dof_actions[env_ids] = dof_target.clone()
        self.prev_forces[env_ids] = ext_force[:, self.root_body[0], :].clone()
        self.prev_torques[env_ids] = ext_torque[:, self.root_body[0], :].clone()

        self.hand_pos[env_ids] = self.hand_pos_reset[env_ids]
        self.hand_rot[env_ids] = self.hand_rot_reset[env_ids]

    def _reset_hand(self, env_ids):
        if self.rsi_enabled and bool(getattr(self.cfg, "wrist_rsi", False)):
            reset_frames = self.sampled_frame_idx[env_ids].long()
            self.hand_pos_reset[env_ids] = self.hand_pos_seq[reset_frames]
            self.hand_rot_reset[env_ids] = self.hand_rot_seq[reset_frames]
            pos_noise = float(getattr(self.cfg, "wrist_rsi_pos_noise", 0.0))
            if pos_noise > 0.0:
                self.hand_pos_reset[env_ids] += pos_noise * torch.randn_like(self.hand_pos_reset[env_ids])
        else:
            self.hand_pos_reset[env_ids] = self.hand_pos_reset[env_ids]
            self.hand_rot_reset[env_ids] = self.hand_rot_reset[env_ids]

        dof_pos = self.hand_dof_pos_reset[env_ids].clone()
        # --- S3 closed-grasp RSI seed (opt-in; cfg.rsi_closed_grasp>0): curl the actuated fingers to a
        # closed pose at reset so the hand starts GRASPING the airborne (rsi_reset_object) object instead
        # of open -> policy learns to MAINTAIN grasp+lift rather than re-grab a falling object (the open
        # reset is why RSI-lift reverted to push-to-lift). 0 = off (open, no behavior change).
        _cg = float(getattr(self.cfg, "rsi_closed_grasp", 0.0))
        if self.rsi_enabled and _cg > 0.0:
            lo = self.hand_dof_lower_limits[env_ids][:, self.actuated_dof_indices]
            hi = self.hand_dof_upper_limits[env_ids][:, self.actuated_dof_indices]
            cg = torch.full((len(env_ids), 1), _cg, device=self.device)
            # demo-conditioned (cfg.rsi_closed_grasp_demo=True): scale curl by how much the demo is
            # contacting at the reset frame -> approach frames open like the demo, grasp/lift frames
            # closed. Fixes seq1 pose (constant curl forced a non-demo hand shape) without weakening
            # seq3's grasp seed (seq3 grasp frames still have high demo contact -> still closed).
            if bool(getattr(self.cfg, "rsi_closed_grasp_demo", False)):
                _fr = self.sampled_frame_idx[env_ids].long()
                _dc = torch.clamp(self.demo_contact_w_seq[_fr].sum(dim=-1, keepdim=True), 0.0, 1.0)
                cg = cg * (0.3 + 0.7 * _dc)   # floor 0.3: approach frames still get some curl so seq3 grasp bootstrap doesn't weaken; grasp frames -> full curl
            dof_pos[:, self.actuated_dof_indices] = lo + cg * (hi - lo)
        dof_vel = torch.zeros_like(self.hand.data.default_joint_vel[env_ids])
        root_vel = torch.zeros_like(self.hand.data.default_root_state[env_ids, 7:13])

        hand_global_force = torch.zeros((len(env_ids), self.hand.num_bodies, 3), device=self.device)
        hand_global_torque = torch.zeros((len(env_ids), self.hand.num_bodies, 3), device=self.device)

        self._set_hand_state(self.hand_pos_reset[env_ids], self.hand_rot_reset[env_ids], dof_pos, dof_vel, root_vel, dof_pos, hand_global_force, hand_global_torque, env_ids)

    def _collect_target(self):
        t = self.episode_length_buf
        self.t = t
        t_next = torch.clamp(t + 1, max=(self.max_episode_length-1))

        # current ref
        self.obj_pos_ref = self.obj_pos_seq[t]
        self.obj_rot_ref = self.obj_rot_seq[t]
        self.obj_linvel_ref = self.obj_linvel_seq[t]
        self.obj_angvel_ref = self.obj_angvel_seq[t]
        self.obj_linvel_value_ref = self.obj_linvel_value_seq[t]
        self.obj_angvel_value_ref = self.obj_angvel_value_seq[t]

        self.fingertip_pos_ref = self.fingertip_pos_seq[t]
        self.mano_kpts_pos_ref = self.mano_kpts_pos_seq[t]
        self.obj_fingertip_pos_ref_offset = self.obj_fingertip_pos_seq_offset[t]
        self.demo_contact_w = self.demo_contact_w_seq[t]

        # next ref
        self.obj_pos_next = self.obj_pos_seq[t_next]
        self.obj_rot_next = self.obj_rot_seq[t_next]
        self.obj_linvel_next = self.obj_linvel_seq[t_next]
        self.obj_angvel_next = self.obj_angvel_seq[t_next]
        self.obj_linvel_value_next = self.obj_linvel_value_seq[t_next]
        self.obj_angvel_value_next = self.obj_angvel_value_seq[t_next]

        self.hand_dof_next = self.hand_dof_seq[t_next]
        self.fingertip_pos_next = self.fingertip_pos_seq[t_next]
        self.mano_kpts_pos_next = self.mano_kpts_pos_seq[t_next]

    def _collect_state(self):
        # data for object
        object_state = self.object.data.root_state_w
        self.obj_pos = object_state[:,:3] - self.scene.env_origins
        self.obj_rot = object_state[:,3:7]
        self.obj_linvel = object_state[:,7:10]
        self.obj_angvel = object_state[:,10:13]

        # data for hand
        hand_state = self.hand.data.root_state_w
        self.hand_pos = hand_state[:, :3] - self.scene.env_origins
        self.hand_rot = hand_state[:, 3:7]
        self.hand_linvel = hand_state[:,7:10]
        self.hand_angvel = hand_state[:,10:13]
        self.hand_dof_pos = self.hand.data.joint_pos
        self.hand_dof_vel = self.hand.data.joint_vel

        # data for handbodies
        body_state = self.hand.data.body_state_w[:, self.hand_bodies]
        hand_bodies_pos = body_state[:, :, :3]
        self.hand_bodies_pos = hand_bodies_pos - self.scene.env_origins.unsqueeze(1)
        self.hand_bodies_rot = body_state[:, :, 3:7]
        self.hand_bodies_linvel = body_state[:, :, 7:10]
        self.hand_bodies_angvel = body_state[:, :, 10:13]

        # data for fingertips
        fingertip_pos = self.hand_bodies_pos[:, self.fingertip_bodies]
        self.fingertip_rot = self.hand_bodies_rot[:, self.fingertip_bodies]
        self.fingertip_linvel = self.hand_bodies_linvel[:, self.fingertip_bodies]
        self.fingertip_angvel = self.hand_bodies_angvel[:, self.fingertip_bodies]

        # normal, axis
        self.normal = quat_apply(self.fingertip_rot, self.fingertip_normal)
        offset = quat_apply(self.fingertip_rot, self.fingertip_offset)
        # Use fingertip contact patches as MANO fingertip keypoints.
        self.hand_kpts_pos[:, self.cfg.MANO_kpts_except_fingertips] = self.hand_bodies_pos[:, self.cfg.body_to_kpts_except_fingertips]
        self.hand_kpts_pos[:, self.cfg.MANO_fingertips] = fingertip_pos + offset

        self.fingertip_pos = self.hand_kpts_pos[:, self.cfg.MANO_fingertips]

        # data for fingertip sensors
        for i in range(self.num_fingertips):
            force = self.contact_sensors[i].data.force_matrix_w
            self.fingertip_contact_forces[:, i] = force[:, 0, 0]
        self.fingertip_contact_forces_buf[:, 0] = torch.clamp_min((self.fingertip_contact_forces * (-self.normal)).sum(dim=-1), 0)
        self.fingertip_contact_forces_buf[:, 1] = torch.norm(self.fingertip_contact_forces, dim=-1)

    def _compute_intermediate_values(self):
        self._collect_target()
        self._collect_state()

        # --- S3 kinematic-object curriculum (opt-in; default OFF via cfg.kinematic_curriculum_steps=0) ---
        # RAIL curriculum-active envs' object onto its demo trajectory each control step, so the policy
        # practices holding an already-airborne, demo-following object (the grasp->lift it can't discover
        # from scratch). curriculum_active is sampled at reset with prob decaying over the window -> smooth
        # release to full dynamics. steps==0 => zero behavior change for every other run/mode.
        if int(getattr(self.cfg, "kinematic_curriculum_steps", 0)) > 0 and getattr(self, "curriculum_active", None) is not None and bool(self.curriculum_active.any()):
            ids = self.curriculum_active.nonzero(as_tuple=False).squeeze(-1)
            tt = torch.clamp(self.t[ids], max=self.obj_pos_seq.shape[0] - 1)
            demo_pos = self.obj_pos_seq[tt]
            demo_rot = self.obj_rot_seq[tt]
            root = self.object.data.default_root_state[ids].clone()
            root[:, :3] = demo_pos + self.scene.env_origins[ids]
            root[:, 3:7] = demo_rot
            root[:, 7:13] = 0.0
            self.object.write_root_state_to_sim(root, env_ids=ids)
            self.obj_pos[ids] = demo_pos
            self.obj_rot[ids] = demo_rot
            self.obj_linvel[ids] = 0.0
            self.obj_angvel[ids] = 0.0

        # TODO: Compute intermediate values used by observations and rewards.
        # delta
        self.delta_obj_pos = self.obj_pos_ref - self.obj_pos
        self.delta_fingertip_pos = torch.norm(self.fingertip_pos - self.fingertip_pos_ref, dim = -1)
        self.fingertip_obj_rel = self.fingertip_pos - self.obj_pos.unsqueeze(1)
        self.delta_fingertip_obj_rel = self.obj_fingertip_pos_ref_offset - self.fingertip_obj_rel

        # delta_value
        self.delta_obj_pos_value = torch.norm(self.delta_obj_pos, dim = -1)

        self.early_terminate = self.delta_obj_pos_value > float(getattr(self.cfg, "early_terminate_distance", 0.3))

        if not self.play:
            # Point visualization for debugging; you may change which points are shown.
            debug_vis1 = self.mano_kpts_pos_ref[:, self.cfg.MANO_fingertips] + self.scene.env_origins.unsqueeze(1)
            self.goal_markers.visualize(debug_vis1.view(-1,3))
            debug_vis2 = self.hand_kpts_pos[:, self.cfg.MANO_fingertips] + self.scene.env_origins.unsqueeze(1)
            self.debug_markers.visualize(debug_vis2.view(-1,3))

    def compute_full_observations(self):
        base_obs = (
            self.obj_pos,
            self.obj_rot,
            self.obj_pos_ref,
            self.obj_rot_ref,
            self.delta_fingertip_pos.view(self.num_envs, -1),
            self.hand_kpts_pos.view(self.num_envs, -1),
            self.mano_kpts_pos_ref.view(self.num_envs, -1),
        )

        obs_mode = getattr(self.cfg, "obs_mode", "current")
        # Single observation representation used for all sequences (grasp_rel).
        if obs_mode != "grasp_rel":
            raise ValueError(f"Unknown obs_mode '{obs_mode}'. Valid modes: {sorted(OBSERVATION_DIMS)}")
        phase = self.episode_length_buf.float().unsqueeze(-1) / max(self.cfg.episode_length - 1, 1)
        contact_force = torch.clamp(
            self.fingertip_contact_forces_buf[:, 0],
            min=0.0,
            max=20.0,
        ) / 20.0
        extras = (
            self.fingertip_obj_rel.view(self.num_envs, -1),
            self.obj_fingertip_pos_ref_offset.view(self.num_envs, -1),
            self.delta_fingertip_obj_rel.view(self.num_envs, -1),
            contact_force,
            phase,
            self.hand_dof_pos[:, self.actuated_dof_indices],
            self.hand_dof_vel[:, self.actuated_dof_indices],
            self.obj_linvel,
            self.obj_angvel,
            self.obj_linvel_ref,
            self.obj_angvel_ref,
        )

        return torch.cat(base_obs + extras, dim=-1)

@torch.jit.script
def scale(x, lower, upper):
    return 0.5 * (x + 1.0) * (upper - lower) + lower

@torch.jit.script
def unscale(x, lower, upper):
    return (2.0 * x - upper - lower) / (upper - lower)

# NOTE(R23 fix): @torch.jit.script removed from compute_rewards. The fn grew so large that
# TorchScript profiling-executor optimization blew up (~11min hang at first rollout, before epoch 0).
# Eager runs this in ~1-2ms/step (negligible vs PhysX). Semantics identical to scripted.
def compute_rewards(
    phase: torch.Tensor,
    delta_obj_pos_value: torch.Tensor,
    hand_kpts_pos: torch.Tensor,
    mano_kpts_pos_ref: torch.Tensor,
    obj_pos: torch.Tensor,
    obj_pos_ref: torch.Tensor,
    obj_start_z: float,
    obj_rot: torch.Tensor,
    obj_rot_ref: torch.Tensor,
    fingertip_obj_rel: torch.Tensor,
    obj_fingertip_pos_ref_offset: torch.Tensor,
    delta_fingertip_obj_rel: torch.Tensor,
    fingertip_contact_force: torch.Tensor,
    demo_contact_w: torch.Tensor,
):
    obj_pos_err = delta_obj_pos_value
    kpt_err = torch.norm(hand_kpts_pos - mano_kpts_pos_ref, dim=-1).mean(dim=-1)
    obj_rot_err_quat = quat_mul(obj_rot_ref, quat_conjugate(obj_rot))
    obj_rot_err = torch.norm(axis_angle_from_quat(obj_rot_err_quat), dim=-1)
    obj_z_err = torch.abs(obj_pos_ref[:, 2] - obj_pos[:, 2])
    obj_ref_lift = torch.clamp(obj_pos_ref[:, 2] - obj_start_z, min=0.0)
    obj_cur_lift = torch.clamp(obj_pos[:, 2] - obj_start_z, min=0.0)
    obj_lift_progress = torch.clamp(obj_cur_lift / torch.clamp(obj_ref_lift, min=0.02), min=0.0, max=1.0)
    obj_ref_lift_gate = torch.clamp(obj_ref_lift / 0.04, min=0.0, max=1.0)
    fingertip_obj_rel_err = torch.norm(delta_fingertip_obj_rel, dim=-1).mean(dim=-1)
    contact_score = 1.0 - torch.exp(-0.2 * torch.clamp(fingertip_contact_force, min=0.0, max=20.0))
    multi_contact = torch.clamp(contact_score.sum(dim=-1) / 3.0, min=0.0, max=1.0)

    sensitive_contact_score = torch.clamp(torch.clamp(fingertip_contact_force, min=0.0, max=1.0) / 0.05, min=0.0, max=1.0)
    sensitive_thumb_contact = sensitive_contact_score[:, 0]
    sensitive_index_contact = sensitive_contact_score[:, 1]
    sensitive_middle_contact = sensitive_contact_score[:, 2]
    sensitive_ring_contact = sensitive_contact_score[:, 3]
    sensitive_little_contact = sensitive_contact_score[:, 4]
    sensitive_opposing_contact = torch.max(sensitive_contact_score[:, 1:], dim=-1)[0]
    sensitive_any_contact = torch.clamp(sensitive_contact_score.sum(dim=-1), min=0.0, max=1.0)

    fingertip_obj_rel_dist = torch.norm(fingertip_obj_rel, dim=-1)
    ref_fingertip_obj_rel_dist = torch.norm(obj_fingertip_pos_ref_offset, dim=-1)
    radial_far_err = torch.clamp(fingertip_obj_rel_dist - ref_fingertip_obj_rel_dist, min=0.0).mean(dim=-1)
    radial_close_reward = torch.exp(-25.0 * radial_far_err)

    contact_count = (fingertip_contact_force > 0.1).to(dtype=torch.float32).sum(dim=-1)

    obj_pos_reward = torch.exp(-20.0 * obj_pos_err)
    kpt_reward = torch.exp(-20.0 * kpt_err)
    obj_rot_reward = torch.exp(-2.0 * obj_rot_err)

    dense_obj_pos_reward = 1.0 / (1.0 + 8.0 * obj_pos_err)
    dense_obj_z_reward = 1.0 / (1.0 + 15.0 * obj_z_err)
    dense_kpt_reward = 1.0 / (1.0 + 10.0 * kpt_err)
    dense_obj_rot_reward = 1.0 / (1.0 + 1.5 * obj_rot_err)
    dense_fingertip_obj_rel_reward = 1.0 / (1.0 + 12.0 * fingertip_obj_rel_err)

    phase_value = torch.clamp(phase, min=0.0, max=1.0)

    # R13: demo-driven contact. Finger selection/timing comes from demo_contact_w (precomputed
    # from the demo's per-finger closest approach), not from hand-coded finger assumptions.
    demo_contact = (demo_contact_w * sensitive_contact_score).sum(dim=-1) / torch.clamp(
        demo_contact_w.sum(dim=-1), min=1.0
    )

    # R14: R13 + world-space hand pose anchoring. Object-relative fingertip targets alone admit
    # mirrored/flipped palm configurations; tracking all 21 demo keypoints pins palm orientation.

    # R16/R17: isolate the object-tracking question for sequence2. Object pose reward is gated
    # by measured fingertip contact so the policy cannot earn most of the object reward before
    # it has actually established a grasp.
    soft_contact_core = torch.clamp(
        0.45 * sensitive_any_contact
        + 0.35 * multi_contact
        + 0.20 * sensitive_thumb_contact * sensitive_opposing_contact,
        min=0.0,
        max=1.0,
    )

    # R18: grasp-only stage for sequence2. This deliberately removes object position/rotation
    # tracking so the policy first learns stable fingertip contact instead of chasing demo motion.
    grasp_contact_gate = torch.clamp(
        0.55 * dense_fingertip_obj_rel_reward + 0.45 * radial_close_reward,
        min=0.0,
        max=1.0,
    )

    # R19: keep R18's grasp behavior, then unlock object lift/tracking only after pinch contact.
    # This is the next stage after grasp-only: without this term the policy has no reason to lift.
    lift_phase = torch.clamp((phase_value - 0.12) / 0.35, min=0.0, max=1.0)

    # R20: sequence2 contact should follow the demo-selected fingers, not hard-coded thumb-index pinch.
    demo_contact_core = torch.clamp(0.75 * demo_contact + 0.25 * soft_contact_core, min=0.0, max=1.0)
    demo_contact_grasp_reward = grasp_contact_gate * demo_contact_core

    cur_closure_gap = torch.stack(
        (
            torch.norm(hand_kpts_pos[:, 4] - hand_kpts_pos[:, 8], dim=-1),
            torch.norm(hand_kpts_pos[:, 4] - hand_kpts_pos[:, 12], dim=-1),
            torch.norm(hand_kpts_pos[:, 8] - hand_kpts_pos[:, 12], dim=-1),
        ),
        dim=-1,
    )
    ref_closure_gap = torch.stack(
        (
            torch.norm(mano_kpts_pos_ref[:, 4] - mano_kpts_pos_ref[:, 8], dim=-1),
            torch.norm(mano_kpts_pos_ref[:, 4] - mano_kpts_pos_ref[:, 12], dim=-1),
            torch.norm(mano_kpts_pos_ref[:, 8] - mano_kpts_pos_ref[:, 12], dim=-1),
        ),
        dim=-1,
    )
    finger_shape_err = torch.abs(cur_closure_gap - ref_closure_gap).mean(dim=-1)
    finger_shape_reward = 1.0 / (1.0 + 18.0 * finger_shape_err)
    wrist_drop_penalty = torch.clamp(
        (mano_kpts_pos_ref[:, 0, 2] - hand_kpts_pos[:, 0, 2] - 0.025) / 0.08,
        min=0.0,
        max=1.0,
    )
    wrist_height_reward = 1.0 - wrist_drop_penalty
    closure_contact_core = torch.clamp(
        0.42 * sensitive_thumb_contact * sensitive_index_contact
        + 0.20 * sensitive_thumb_contact * sensitive_middle_contact
        + 0.18 * demo_contact_core
        + 0.20 * multi_contact,
        min=0.0,
        max=1.0,
    )
    closure_contact_reward = grasp_contact_gate * closure_contact_core
    drape_contact_gate = torch.clamp(0.5 * sensitive_any_contact + 0.5 * contact_count / 3.0, min=0.0, max=1.0)
    drape_penalty = wrist_drop_penalty * drape_contact_gate

    micro_lift_gate = torch.clamp(obj_cur_lift / 0.025, min=0.0, max=1.0)
    structural_lift_quality = torch.clamp(
        0.24 * dense_obj_pos_reward
        + 0.18 * dense_obj_z_reward
        + 0.12 * dense_obj_rot_reward
        + 0.16 * dense_kpt_reward
        + 0.16 * closure_contact_reward
        + 0.08 * finger_shape_reward
        + 0.06 * wrist_height_reward,
        min=0.0,
        max=1.0,
    )
    micro_lift_reward = obj_ref_lift_gate * micro_lift_gate * (0.45 + 0.55 * closure_contact_reward)
    structural_pre_lift_reward = torch.clamp(
        0.32 * closure_contact_reward
        + 0.18 * demo_contact_grasp_reward
        + 0.14 * finger_shape_reward
        + 0.12 * dense_fingertip_obj_rel_reward
        + 0.10 * dense_kpt_reward
        + 0.08 * wrist_height_reward
        + 0.06 * radial_close_reward
        - 0.10 * drape_penalty,
        min=0.0,
    )
    structural_phase = torch.clamp(torch.maximum(obj_ref_lift_gate, lift_phase), min=0.0, max=1.0)

    # === Absolute lift-height gate (used by the final reward) ===================
    # The rotation+position TRACK reward is gated by a SOFT ABSOLUTE-height gate (not a
    # ratio cur/ref). This blocks the "tabletop-flip" cheat: matching the demo's ~180deg
    # object rotation only earns credit once the object is genuinely OFF the table by an
    # absolute margin, so rolling/tipping it in place earns ~0 rotation/track. SOFT
    # (dead-zone 2cm, full at 10cm) so structural_pre_lift + micro_lift still supply the
    # lift gradient -> no hard-zero gradient death.
    # Tunables: 0.02 = dead-zone floor (m), 0.08 = ramp span (full credit at floor+span=10cm).
    abs_lift_gate = torch.clamp((obj_cur_lift - 0.02) / 0.08, min=0.0, max=1.0)

    # === Final reward: load-bearing demo-contact gate ===========================
    # Gate on DEMO-CONSISTENT, LOAD-BEARING contact, not raw contact or hardcoded fingers.
    # demo_contact_grasp_reward & dense_fingertip_obj_rel_reward follow each sequence's own
    # per-finger demo schedule (general across seqs). load_bearing = abs_lift * demo_contact *
    # fingertip_rel -> only demo-consistent contact MAINTAINED while the object is genuinely
    # airborne scores (table-contact farming and push-to-lift earn ~0). The soft-grasp floor is
    # low so lift/track credit depends on a real grasp; raw contact is NOT rewarded.
    grasp_quality = torch.clamp(
        0.35 * demo_contact_grasp_reward
        + 0.25 * closure_contact_reward
        + 0.20 * dense_fingertip_obj_rel_reward
        + 0.10 * wrist_height_reward
        + 0.10 * finger_shape_reward
        - 0.10 * drape_penalty,
        min=0.0,
        max=1.0,
    )
    grasp_gate = torch.clamp((grasp_quality - 0.35) / 0.35, min=0.0, max=1.0)
    soft_grasp_gate = 0.12 + 0.88 * grasp_gate
    track_reward = obj_ref_lift_gate * abs_lift_gate * soft_grasp_gate * (0.45 + 0.55 * structural_lift_quality)
    load_bearing_grasp_reward = obj_ref_lift_gate * abs_lift_gate * demo_contact_grasp_reward * dense_fingertip_obj_rel_reward
    phase_reward = torch.clamp(
        0.18 * structural_pre_lift_reward
        + 0.20 * micro_lift_reward
        + 0.26 * track_reward
        + 0.22 * load_bearing_grasp_reward
        + 0.08 * demo_contact_grasp_reward
        + 0.06 * dense_fingertip_obj_rel_reward
        - 0.08 * drape_penalty,
        min=0.0,
    )
    unified_reward = torch.clamp(
        (1.0 - structural_phase) * structural_pre_lift_reward
        + structural_phase * phase_reward,
        min=0.0,
    )

    # ── Unified reward ───────────────────────────────────────────────────────────
    # All sequences (seq1/seq2/seq3) train from scratch with this SINGLE reward
    # (the load-bearing demo-contact gated reward defined above). Experimental ablation
    # reward modes were removed for submission; their history is preserved in git.
    reward = unified_reward

    # Diagnostics for the unified reward + the metrics peek_tb reads.
    logs_dict = {
        "reward/total": reward,
        "reward/keypoint": kpt_reward,
        "reward/object_pos": obj_pos_reward,
        "reward/object_rot": obj_rot_reward,
        "reward/dense_fingertip_object_rel": dense_fingertip_obj_rel_reward,
        "reward/demo_contact_grasp": demo_contact_grasp_reward,
        "reward/closure_contact": closure_contact_reward,
        "reward/finger_shape": finger_shape_reward,
        "reward/wrist_height": wrist_height_reward,
        "reward/structural_pre_lift": structural_pre_lift_reward,
        "reward/micro_lift": micro_lift_reward,
        "reward/structural_lift_quality": structural_lift_quality,
        "reward/track": track_reward,
        "reward/load_bearing_grasp": load_bearing_grasp_reward,
        "penalty/drape": drape_penalty,
        "phase/object_ref_lift_gate": obj_ref_lift_gate,
        "phase/abs_lift_gate": abs_lift_gate,
        "phase/structural_w": structural_phase,
        "object/current_lift": obj_cur_lift,
        "object/reference_lift": obj_ref_lift,
        "object/lift_progress": obj_lift_progress,
        "error/keypoint": kpt_err,
        "error/object_pos": obj_pos_err,
        "contact/count": contact_count,
        "contact/thumb": sensitive_thumb_contact,
        "contact/index": sensitive_index_contact,
        "contact/middle": sensitive_middle_contact,
        "contact/ring": sensitive_ring_contact,
        "contact/little": sensitive_little_contact,
    }

    return reward, logs_dict

# Utils
def quat_to_6d(quat: torch.Tensor) -> torch.Tensor:
    return matrix_to_rotation_6d(matrix_from_quat(F.normalize(quat, dim=-1)))

def rotation_6d_to_matrix(rot_6d: torch.Tensor) -> torch.Tensor:
    a1 = rot_6d[..., 0:3]
    a2 = rot_6d[..., 3:6]
    b1 = F.normalize(a1, dim=-1)
    b2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-2)

def matrix_to_rotation_6d(matrix: torch.Tensor) -> torch.Tensor:
    return matrix[..., :2, :].clone().reshape(*matrix.shape[:-2], 6)

def matrix_to_axis_angle(matrix: torch.Tensor) -> torch.Tensor:
    return axis_angle_from_quat(quat_from_matrix(matrix))
