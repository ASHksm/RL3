#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors

Neural network model for Gorge Chase PPO.
峡谷追猎 PPO 神经网络模型。
"""

import torch
import torch.nn as nn
import numpy as np

from agent_ppo.conf.conf import Config


def make_fc_layer(in_features, out_features):
    """Create a linear layer with orthogonal initialization.

    创建正交初始化的线性层。
    """
    fc = nn.Linear(in_features, out_features)
    nn.init.orthogonal_(fc.weight.data)
    nn.init.zeros_(fc.bias.data)
    return fc


def make_cnn_layer(in_channels, out_channels, kernel_size, stride=1, padding=0):
    """Create a CNN layer with orthogonal initialization.

    创建正交初始化的CNN层。
    """
    cnn = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
    nn.init.orthogonal_(cnn.weight.data)
    nn.init.zeros_(cnn.bias.data)
    return cnn


class Model(nn.Module):
    """CNN + MLP backbone + Actor/Critic dual heads.

    CNN + MLP 骨干 + Actor/Critic 双头。
    """

    def __init__(self, device=None):
        super().__init__()
        self.model_name = "gorge_chase_cnn"
        self.device = device

        input_dim = Config.DIM_OF_OBSERVATION
        hidden_dim = 512
        mid_dim = 256
        action_num = Config.ACTION_NUM
        value_num = Config.VALUE_NUM
        
        # Map feature starts at index 25 (after hero, monsters, buff, treasure features)
        # Map feature is 16D, which can be reshaped to 4x4
        self.map_feature_start = 4 + 7 + 7 + 7 + 7  # Hero(4) + Monster1(7) + Monster2(7) + Buff(7) + Treasure(7)
        
        # CNN for map processing (21x21 input)
        self.cnn = nn.Sequential(
            make_cnn_layer(1, 64, 3, padding=1),  # 21x21 -> 21x21
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 21x21 -> 10x10 (floor)
            make_cnn_layer(64, 128, 3, padding=1),  # 10x10 -> 10x10
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 10x10 -> 5x5
            make_cnn_layer(128, 256, 3, padding=1),  # 5x5 -> 5x5
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 5x5 -> 2x2 (floor)
            nn.Flatten(),  # 2x2x256 = 1024
        )
        
        # Calculate CNN output size
        cnn_output_size = 256 * 2 * 2  # 1024
        
        # MLP for other features
        other_features_size = input_dim - 441  # Subtract map features
        
        # Shared backbone
        self.backbone = nn.Sequential(
            make_fc_layer(other_features_size + cnn_output_size, hidden_dim),
            nn.ReLU(),
            make_fc_layer(hidden_dim, mid_dim),
            nn.ReLU(),
        )

        # Actor head / 策略头
        self.actor_head = make_fc_layer(mid_dim, action_num)

        # Critic head / 价值头
        self.critic_head = make_fc_layer(mid_dim, value_num)

    def forward(self, obs, inference=False):
        # Extract map features and reshape to 21x21
        map_features = obs[:, self.map_feature_start:self.map_feature_start+441]
        map_features = map_features.view(-1, 1, 21, 21)  # (batch, channels, height, width)
        
        # Extract other features
        other_features = torch.cat([
            obs[:, :self.map_feature_start],
            obs[:, self.map_feature_start+441:]
        ], dim=1)
        
        # Process map features with CNN
        cnn_output = self.cnn(map_features)
        
        # Combine features
        combined_features = torch.cat([other_features, cnn_output], dim=1)
        
        # Process through MLP backbone
        hidden = self.backbone(combined_features)
        
        # Generate outputs
        logits = self.actor_head(hidden)
        value = self.critic_head(hidden)
        return logits, value

    def set_train_mode(self):
        self.train()

    def set_eval_mode(self):
        self.eval()
