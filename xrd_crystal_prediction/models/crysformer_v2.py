"""
Crysformer V2 - 正确理解任务的晶体结构预测模型

主要改进：
1. 原子类型和数量作为输入条件，而非预测目标
2. 利用氧化态信息
3. 晶格参数考虑对称性约束
4. 角度离散化预测
5. 原子位置物理约束
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
import math
import numpy as np


class LatticeSymmetryModule(nn.Module):
    """晶格参数对称性模块"""
    def __init__(self, hidden_dim: int):
        super().__init__()
        
        # 预测晶格类型
        self.lattice_type_classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, 7)  # 7种晶系
        )
        
        # 预测晶格参数
        self.lattice_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 3)  # 最多3个独立参数
        )
        
        # 角度分类器（离散化）
        self.angle_classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, 5 * 3)  # 5个角度选项 × 3个角度
        )
        
        # 常见角度
        self.register_buffer('angle_options', torch.tensor([30.0, 60.0, 90.0, 120.0, 150.0]))
        
    def forward(self, global_features: torch.Tensor) -> Dict[str, torch.Tensor]:
        # 预测晶系类型
        lattice_type_logits = self.lattice_type_classifier(global_features)
        lattice_type = F.softmax(lattice_type_logits, dim=-1)
        
        # 预测晶格参数
        lattice_params_raw = self.lattice_predictor(global_features)
        lattice_params_raw = F.softplus(lattice_params_raw) + 1.0  # 确保正值
        
        # 根据晶系类型应用对称性约束
        batch_size = global_features.shape[0]
        a = lattice_params_raw[:, 0]
        b = lattice_params_raw[:, 1] 
        c = lattice_params_raw[:, 2]
        
        # 简化处理：使用概率加权
        # 立方晶系 (a=b=c)
        cubic_weight = lattice_type[:, 0:1]
        # 四方晶系 (a=b≠c)
        tetragonal_weight = lattice_type[:, 1:2]
        # 六方晶系 (a=b≠c)
        hexagonal_weight = lattice_type[:, 2:3]
        # 正交晶系 (a≠b≠c)
        orthorhombic_weight = lattice_type[:, 3:4]
        # 其他晶系
        other_weight = lattice_type[:, 4:].sum(dim=1, keepdim=True)
        
        # 应用对称性
        avg_abc = (a + b + c) / 3
        avg_ab = (a + b) / 2
        
        # 确保维度匹配
        a = a.unsqueeze(-1)  # [batch, 1]
        b = b.unsqueeze(-1)  # [batch, 1]
        c = c.unsqueeze(-1)  # [batch, 1]
        avg_abc = avg_abc.unsqueeze(-1)  # [batch, 1]
        avg_ab = avg_ab.unsqueeze(-1)  # [batch, 1]
        
        a_final = (cubic_weight * avg_abc + 
                   (tetragonal_weight + hexagonal_weight) * avg_ab +
                   (orthorhombic_weight + other_weight) * a).squeeze(-1)
        
        b_final = (cubic_weight * avg_abc + 
                   (tetragonal_weight + hexagonal_weight) * avg_ab +
                   (orthorhombic_weight + other_weight) * b).squeeze(-1)
        
        c_final = (cubic_weight * avg_abc + 
                   (tetragonal_weight + hexagonal_weight + orthorhombic_weight + other_weight) * c).squeeze(-1)
        
        # 预测角度（离散化）
        angle_logits = self.angle_classifier(global_features)
        angle_logits = angle_logits.view(batch_size, 3, 5)  # [batch, 3 angles, 5 options]
        angle_probs = F.softmax(angle_logits, dim=-1)
        
        # 选择最可能的角度
        angles = torch.matmul(angle_probs, self.angle_options)
        
        # 应用晶系约束到角度
        # 立方/四方/正交：90°
        # 六方：α=β=90°, γ=120°
        # 其他：自由
        alpha = (cubic_weight * 90.0 + 
                tetragonal_weight * 90.0 +
                hexagonal_weight * 90.0 +
                orthorhombic_weight * 90.0 +
                other_weight * angles[:, 0:1]).squeeze(-1)
        
        beta = (cubic_weight * 90.0 + 
               tetragonal_weight * 90.0 +
               hexagonal_weight * 90.0 +
               orthorhombic_weight * 90.0 +
               other_weight * angles[:, 1:2]).squeeze(-1)
        
        gamma = (cubic_weight * 90.0 + 
                tetragonal_weight * 90.0 +
                hexagonal_weight * 120.0 +
                orthorhombic_weight * 90.0 +
                other_weight * angles[:, 2:3]).squeeze(-1)
        
        return {
            'lattice_params': torch.stack([a_final, b_final, c_final, alpha, beta, gamma], dim=1),
            'lattice_type_logits': lattice_type_logits,
            'angle_logits': angle_logits
        }


class AtomPositionPredictor(nn.Module):
    """原子位置预测器，考虑原子类型和氧化态"""
    def __init__(self, hidden_dim: int, num_elements: int = 100):
        super().__init__()
        
        # 元素嵌入（包含氧化态信息）
        self.element_embedding = nn.Embedding(num_elements, hidden_dim // 2)
        self.oxidation_embedding = nn.Linear(1, hidden_dim // 2)
        
        # 位置预测网络
        self.position_net = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 3)  # x, y, z
        )
        
        # 原子间相互作用
        self.interaction_net = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=8,
                dim_feedforward=hidden_dim * 4,
                dropout=0.1,
                batch_first=True
            ),
            num_layers=3
        )
        
    def forward(self, 
                global_features: torch.Tensor,
                atom_types: torch.Tensor,
                oxidation_states: torch.Tensor,
                atom_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            global_features: [batch_size, hidden_dim]
            atom_types: [batch_size, max_atoms] 原子类型索引
            oxidation_states: [batch_size, max_atoms] 氧化态
            atom_mask: [batch_size, max_atoms] 有效原子掩码
        
        Returns:
            positions: [batch_size, max_atoms, 3] 分数坐标
        """
        batch_size, max_atoms = atom_types.shape
        
        # 原子特征嵌入
        element_feat = self.element_embedding(atom_types)  # [batch, max_atoms, hidden/2]
        oxidation_feat = self.oxidation_embedding(oxidation_states.unsqueeze(-1))  # [batch, max_atoms, hidden/2]
        
        # 组合原子特征
        atom_features = torch.cat([element_feat, oxidation_feat], dim=-1)  # [batch, max_atoms, hidden]
        
        # 添加全局特征
        global_expanded = global_features.unsqueeze(1).expand(-1, max_atoms, -1)
        combined_features = torch.cat([atom_features, global_expanded], dim=-1)  # [batch, max_atoms, hidden*2]
        
        # 初始位置预测
        initial_positions = torch.sigmoid(self.position_net(combined_features))  # [batch, max_atoms, 3]
        
        # 原子间相互作用refinement
        # 直接使用atom_features作为输入
        interaction_input = atom_features
        
        # 应用mask
        src_key_padding_mask = ~atom_mask  # Transformer需要True表示padding
        refined_features = self.interaction_net(interaction_input, src_key_padding_mask=src_key_padding_mask)
        
        # 最终位置预测
        refined_positions = torch.sigmoid(self.position_net(
            torch.cat([refined_features, global_expanded], dim=-1)
        ))
        
        # 应用物理约束（可选）
        # 例如：确保原子间最小距离
        refined_positions = self._apply_minimum_distance_constraint(refined_positions, atom_mask)
        
        return refined_positions
    
    def _apply_minimum_distance_constraint(self, positions: torch.Tensor, mask: torch.Tensor, min_dist: float = 0.1) -> torch.Tensor:
        """确保原子间最小距离约束"""
        # 避免in-place操作，创建副本
        constrained_positions = positions.clone()
        batch_size, max_atoms, _ = positions.shape
        
        for b in range(batch_size):
            valid_atoms = mask[b].nonzero().squeeze(-1)
            if len(valid_atoms) > 1:
                pos = constrained_positions[b, valid_atoms].clone()
                # 计算距离矩阵
                dist_matrix = torch.cdist(pos, pos)
                
                # 找到太近的原子对
                too_close = (dist_matrix < min_dist) & (dist_matrix > 0)
                if too_close.any():
                    # 简单处理：添加小的随机扰动
                    noise = torch.randn_like(pos) * 0.01
                    pos = pos + noise
                    constrained_positions[b, valid_atoms] = pos
        
        return constrained_positions


class CrysformerV2(nn.Module):
    """
    改进的Crysformer模型
    - 原子类型和数量作为输入
    - 考虑氧化态信息
    - 晶格参数对称性约束
    - 角度离散化
    """
    def __init__(self,
                 pxrd_dim: int = 4000,
                 hidden_dim: int = 256,
                 num_elements: int = 100,
                 dropout: float = 0.1):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        
        # PXRD编码器（1D CNN）
        self.pxrd_encoder = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=7, padding=3),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(256, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
        
        # 成分编码器（包含氧化态）
        self.composition_encoder = nn.Sequential(
            nn.Linear(num_elements * 2, hidden_dim),  # 元素计数 + 氧化态
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
        
        # 全局特征融合
        self.global_fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # 晶格参数预测（带对称性）
        self.lattice_module = LatticeSymmetryModule(hidden_dim)
        
        # 原子位置预测
        self.position_predictor = AtomPositionPredictor(hidden_dim, num_elements)
        
    def forward(self,
                pxrd: torch.Tensor,
                atom_counts: torch.Tensor,
                oxidation_states: torch.Tensor,
                atom_types: torch.Tensor,
                atom_mask: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            pxrd: [batch_size, pxrd_dim] PXRD图谱
            atom_counts: [batch_size, num_elements] 每种元素的数量
            oxidation_states: [batch_size, max_atoms] 每个原子的氧化态
            atom_types: [batch_size, max_atoms] 每个原子的类型索引
            atom_mask: [batch_size, max_atoms] 有效原子掩码
        
        Returns:
            包含晶格参数和原子位置的字典
        """
        batch_size = pxrd.shape[0]
        
        # 编码PXRD
        pxrd_feat = self.pxrd_encoder(pxrd.unsqueeze(1))
        
        # 编码成分（包含氧化态信息）
        # 计算每种元素的平均氧化态
        avg_oxidation = torch.zeros(batch_size, self.composition_encoder[0].in_features // 2).to(pxrd.device)
        for b in range(batch_size):
            for elem_idx in range(avg_oxidation.shape[1]):
                elem_mask = (atom_types[b] == elem_idx) & atom_mask[b]
                if elem_mask.any():
                    avg_oxidation[b, elem_idx] = oxidation_states[b, elem_mask].mean()
        
        composition_input = torch.cat([atom_counts, avg_oxidation], dim=-1)
        comp_feat = self.composition_encoder(composition_input)
        
        # 全局特征融合
        global_feat = self.global_fusion(torch.cat([pxrd_feat, comp_feat], dim=-1))
        
        # 预测晶格参数
        lattice_output = self.lattice_module(global_feat)
        
        # 预测原子位置
        positions = self.position_predictor(global_feat, atom_types, oxidation_states, atom_mask)
        
        return {
            'lattice_params': lattice_output['lattice_params'],
            'lattice_type_logits': lattice_output['lattice_type_logits'],
            'angle_logits': lattice_output['angle_logits'],
            'positions': positions,
            # 原子类型不需要预测，直接从输入传递
            'atom_types': atom_types,
            'atom_mask': atom_mask
        }