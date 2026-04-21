#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors

Agent class for Gorge Chase PPO.
峡谷追猎 PPO Agent 主类。
"""

import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

import numpy as np
from kaiwudrl.interface.agent import BaseAgent

from agent_ppo.algorithm.algorithm import Algorithm
from agent_ppo.conf.conf import Config
from agent_ppo.feature.definition import ActData, ObsData
from agent_ppo.feature.preprocessor import Preprocessor
from agent_ppo.model.model import Model


class Agent(BaseAgent):
    def __init__(self, agent_type="player", device=None, logger=None, monitor=None):
        torch.manual_seed(0)
        self.device = device
        self.model = Model(device).to(self.device)
        self.optimizer = torch.optim.Adam(
            params=self.model.parameters(),
            lr=Config.INIT_LEARNING_RATE_START,
            betas=(0.9, 0.999),
            eps=1e-8,
        )
        self.algorithm = Algorithm(self.model, self.optimizer, self.device, logger, monitor)
        self.preprocessor = Preprocessor()
        self.last_action = -1
        self.logger = logger
        self.monitor = monitor
        self.flash_cooldown = 0
        self.flash_range_cardinal = 10.0
        self.flash_range_diagonal = 8.0
        self.flash_cooldown_duration = 50
        super().__init__(agent_type, device, logger, monitor)

    def reset(self, env_obs=None):
        """Reset per-episode state.

        每局开始时重置状态。
        """
        self.preprocessor.reset()
        self.last_action = -1
        self.flash_cooldown = 0

    def observation_process(self, env_obs):
        """Convert raw env_obs to ObsData and remain_info.

        将原始观测转换为 ObsData 和 remain_info。
        """
        feature, legal_action, reward = self.preprocessor.feature_process(env_obs, self.last_action)
        obs_data = ObsData(
            feature=list(feature),
            legal_action=legal_action,
        )
        remain_info = {"reward": reward}
        return obs_data, remain_info

    def predict(self, list_obs_data):
        """Stochastic inference for training (exploration).

        训练时随机采样动作（探索）。
        """
        feature = list_obs_data[0].feature
        legal_action = list_obs_data[0].legal_action

        # 递减闪现冷却
        if self.flash_cooldown > 0:
            self.flash_cooldown -= 1

        logits, value, prob = self._run_model(feature, legal_action)

        flash_utility_idx = 472
        if flash_utility_idx < len(feature) and feature[flash_utility_idx] > 0.3:
            if self.flash_cooldown == 0:
                best_legal_action = self._select_flash_direction_from_obs(list_obs_data[0])
                if best_legal_action is not None:
                    self.logger.info(f"Using flash in training! Utility: {feature[flash_utility_idx]:.2f}")
                    self.flash_cooldown = self.flash_cooldown_duration
                    return [
                        ActData(
                            action=[best_legal_action],
                            d_action=[best_legal_action],
                            prob=list(prob),
                            value=value,
                        )
                    ]

        action = self._legal_sample(prob, use_max=False)
        d_action = self._legal_sample(prob, use_max=True)

        return [
            ActData(
                action=[action],
                d_action=[d_action],
                prob=list(prob),
                value=value,
            )
        ]

    def exploit(self, env_obs):
        """Greedy inference for evaluation.

        评估时贪心选择动作（利用）。
        """
        if self.flash_cooldown > 0:
            self.flash_cooldown -= 1

        feature, legal_action, reward = self.preprocessor.feature_process(env_obs, self.last_action)

        flash_utility_idx = 472
        flash_utility = feature[flash_utility_idx] if flash_utility_idx < len(feature) else 0.0

        if flash_utility > 0.3 and self.flash_cooldown == 0:
            best_action = self._select_flash_target(env_obs)
            if best_action is not None:
                observation = env_obs["observation"]
                frame_state = observation["frame_state"]
                map_info = observation["map_info"]
                hero = frame_state["heroes"]
                hero_pos = hero["pos"]
                target_pos = self._calculate_flash_target(hero_pos, best_action, map_info)

                if target_pos:
                    self.logger.info(f"Using flash! Utility: {flash_utility:.2f}, Target: {target_pos}")
                    self.flash_cooldown = self.flash_cooldown_duration
                    self.last_action = best_action
                    env_obs['used_flash'] = True
                    return best_action

        obs_data = ObsData(
            feature=list(feature),
            legal_action=legal_action,
        )
        act_data = self.predict([obs_data])
        return self.action_process(act_data[0], is_stochastic=False)

    def _calculate_flash_distance(self, action):
        """Calculate flash distance based on action direction.

        上下左右闪现10格，斜向闪现8格。
        """
        if action in [0, 1, 2, 3]:
            return self.flash_range_cardinal
        else:
            return self.flash_range_diagonal

    def _calculate_flash_target(self, hero_pos, action, map_info):
        """Calculate flash target position with obstacle detection and fallback.

        计算闪现目标位置，包含障碍物检测和回退逻辑。
        """
        direction_vectors = {
            0: (-1, 0),
            1: (0, 1),
            2: (1, 0),
            3: (0, -1),
            4: (-1, 1),
            5: (1, 1),
            6: (-1, -1),
            7: (1, -1),
        }

        dx, dy = direction_vectors[action]
        distance = self._calculate_flash_distance(action)

        steps = int(distance)
        step_size = distance / steps if steps > 0 else distance

        for i in range(1, steps + 1):
            current_distance = step_size * i
            target_x = hero_pos["x"] + dx * current_distance
            target_z = hero_pos["z"] + dy * current_distance

            if target_x < 0 or target_x >= 128 or target_z < 0 or target_z >= 128:
                continue

            if self._is_position_valid(target_x, target_z, map_info):
                if i == steps:
                    return (target_x, target_z)
                else:
                    next_distance = step_size * (i + 1)
                    next_x = hero_pos["x"] + dx * next_distance
                    next_z = hero_pos["z"] + dy * next_distance

                    if next_x < 0 or next_x >= 128 or next_z < 0 or next_z >= 128:
                        return (target_x, target_z)

                    if not self._is_position_valid(next_x, next_z, map_info):
                        return (target_x, target_z)

        return None

    def _select_flash_target(self, env_obs):
        """Select the best target position for flash.

        选择闪现的最佳目标位置。
        """
        observation = env_obs["observation"]
        frame_state = observation["frame_state"]
        map_info = observation["map_info"]

        hero = frame_state["heroes"]
        hero_pos = hero["pos"]
        monsters = frame_state.get("monsters", [])
        buffs = frame_state.get("buffs", [])
        treasures = frame_state.get("treasures", [])

        best_action = None
        best_score = -float('inf')

        for action in range(8):
            target_pos = self._calculate_flash_target(hero_pos, action, map_info)
            if not target_pos:
                continue

            target_x, target_z = target_pos

            score = 0.0

            for monster in monsters:
                if monster.get("is_in_view", 0):
                    m_pos = monster["pos"]
                    dist = np.sqrt((target_x - m_pos["x"]) ** 2 + (target_z - m_pos["z"]) ** 2)
                    score += dist * 0.1

            for buff in buffs:
                buff_pos = buff["pos"]
                dist = np.sqrt((target_x - buff_pos["x"]) ** 2 + (target_z - buff_pos["z"]) ** 2)
                if dist < 15.0:
                    score += (15.0 - dist) * 0.1

            for treasure in treasures:
                treasure_pos = treasure["pos"]
                dist = np.sqrt((target_x - treasure_pos["x"]) ** 2 + (target_z - treasure_pos["z"]) ** 2)
                if dist < 20.0:
                    score += (20.0 - dist) * 0.15

            center_x, center_y = 64.0, 64.0
            dist_to_center = np.sqrt((target_x - center_x) ** 2 + (target_z - center_y) ** 2)
            score += dist_to_center * 0.01

            if score > best_score:
                best_score = score
                best_action = action

        return best_action

    def _select_flash_direction_from_obs(self, obs_data):
        """Select best flash direction from ObsData (for training).

        从ObsData中选择最佳闪现方向（用于训练时）。
        """
        feature = obs_data.feature

        monster1_dir_x = feature[9] if feature[4] > 0 else 0.0
        monster1_dir_y = feature[10] if feature[4] > 0 else 0.0

        monster2_dir_x = feature[16] if feature[11] > 0 else 0.0
        monster2_dir_y = feature[17] if feature[11] > 0 else 0.0

        direction_vectors = {
            0: (-1, 0),
            1: (0, 1),
            2: (1, 0),
            3: (0, -1),
            4: (-1, 1),
            5: (1, 1),
            6: (-1, -1),
            7: (1, -1),
        }

        avg_danger_x = 0.0
        avg_danger_y = 0.0
        monster_count = 0

        if feature[4] > 0:
            avg_danger_x += monster1_dir_x
            avg_danger_y += monster1_dir_y
            monster_count += 1
        if feature[11] > 0:
            avg_danger_x += monster2_dir_x
            avg_danger_y += monster2_dir_y
            monster_count += 1

        if monster_count == 0:
            return None

        danger_mag = np.sqrt(avg_danger_x**2 + avg_danger_y**2)
        if danger_mag > 0:
            avg_danger_x /= danger_mag
            avg_danger_y /= danger_mag

        best_action = None
        best_score = -float('inf')

        for action in range(8):
            dx, dy = direction_vectors[action]
            escape_score = -(dx * avg_danger_x + dy * avg_danger_y)

            if escape_score > best_score:
                best_score = escape_score
                best_action = action

        return best_action

    def _is_position_valid(self, x, z, map_info):
        """Check if a position is valid (not in a wall).

        检查位置是否有效（不在墙内）。
        """
        if map_info is None or len(map_info) < 13:
            return True

        center = len(map_info) // 2
        map_x = int(center + (x - 64) / 4)
        map_z = int(center + (z - 64) / 4)

        if 0 <= map_x < len(map_info) and 0 <= map_z < len(map_info[0]):
            return map_info[map_x][map_z] == 0

        return False

    def learn(self, list_sample_data):
        """Train the model.

        训练模型。
        """
        return self.algorithm.learn(list_sample_data)

    def save_model(self, path=None, id="1"):
        """Save model checkpoint.

        保存模型检查点。
        """
        model_file_path = f"{path}/model.ckpt-{str(id)}.pkl"
        state_dict_cpu = {k: v.clone().cpu() for k, v in self.model.state_dict().items()}
        torch.save(state_dict_cpu, model_file_path)
        self.logger.info(f"save model {model_file_path} successfully")

    def load_model(self, path=None, id="1"):
        """Load model checkpoint.

        加载模型检查点。
        """
        model_file_path = f"{path}/model.ckpt-{str(id)}.pkl"
        self.model.load_state_dict(torch.load(model_file_path, map_location=self.device))
        self.logger.info(f"load model {model_file_path} successfully")

    def action_process(self, act_data, is_stochastic=True):
        """Unpack ActData to int action and update last_action.

        解包 ActData 为 int 动作并记录 last_action。
        """
        action = act_data.action if is_stochastic else act_data.d_action
        self.last_action = int(action[0])
        return int(action[0])

    def _run_model(self, feature, legal_action):
        """Run model inference, return logits, value, prob.

        执行模型推理，返回 logits、value 和动作概率。
        """
        self.model.set_eval_mode()
        obs_tensor = torch.tensor(np.array([feature]), dtype=torch.float32).to(self.device)

        with torch.no_grad():
            logits, value = self.model(obs_tensor, inference=True)

        logits_np = logits.cpu().numpy()[0]
        value_np = value.cpu().numpy()[0]

        legal_action_np = np.array(legal_action, dtype=np.float32)
        prob = self._legal_soft_max(logits_np, legal_action_np)

        return logits_np, value_np, prob

    def _legal_soft_max(self, input_hidden, legal_action):
        """Softmax with legal action masking (numpy).

        合法动作掩码下的 softmax（numpy 版）。
        """
        _w, _e = 1e20, 1e-5
        tmp = input_hidden - _w * (1.0 - legal_action)
        tmp_max = np.max(tmp, keepdims=True)
        tmp = np.clip(tmp - tmp_max, -_w, 1)
        tmp = (np.exp(tmp) + _e) * legal_action
        return tmp / (np.sum(tmp, keepdims=True) * 1.00001)

    def _legal_sample(self, probs, use_max=False):
        """Sample action from probability distribution.

        按概率分布采样动作。
        """
        if use_max:
            return int(np.argmax(probs))
        return int(np.argmax(np.random.multinomial(1, probs, size=1)))