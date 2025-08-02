"""
改进的晶体结构损失函数
- 不需要预测原子类型（已知）
- 角度离散化损失
- 物理约束损失
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional


class CrystalLossV2(nn.Module):
    """
    改进的损失函数
    """
    def __init__(self, config: Dict):
        super().__init__()
        
        # 损失权重
        self.lattice_length_weight = config.get('lattice_length_weight', 1.0)
        self.lattice_angle_weight = config.get('lattice_angle_weight', 1.0)
        self.lattice_type_weight = config.get('lattice_type_weight', 0.5)
        self.position_weight = config.get('position_weight', 1.0)
        self.constraint_weight = config.get('constraint_weight', 0.1)
        
        # 空间群权重降低（因为都是P1）
        self.space_group_weight = config.get('space_group_weight', 0.1)
        
        # 损失函数
        self.mse_loss = nn.MSELoss()
        self.ce_loss = nn.CrossEntropyLoss()
        
        # 最小原子间距
        self.min_distance = config.get('min_atomic_distance', 0.1)
        
    def forward(self, predictions: Dict[str, torch.Tensor], 
                targets: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        计算总损失
        
        Args:
            predictions: 模型预测
                - lattice_params: [batch_size, 6] (a,b,c,α,β,γ)
                - lattice_type_logits: [batch_size, 7] 晶系分类
                - angle_logits: [batch_size, 3, 5] 角度离散分类
                - positions: [batch_size, max_atoms, 3]
            targets: 真实标签
                - lattice_params: [batch_size, 6]
                - positions: [batch_size, max_atoms, 3]
                - atom_mask: [batch_size, max_atoms]
        """
        losses = {}
        
        # 1. 晶格长度损失 (a, b, c)
        pred_lengths = predictions['lattice_params'][:, :3]
        true_lengths = targets['lattice_params'][:, :3]
        
        # 使用相对误差
        length_loss = torch.abs(pred_lengths - true_lengths) / (true_lengths + 1e-6)
        losses['lattice_length_loss'] = length_loss.mean() * self.lattice_length_weight
        
        # 2. 晶格角度损失（离散化）
        if 'angle_logits' in predictions:
            pred_angles = predictions['lattice_params'][:, 3:6]
            true_angles = targets['lattice_params'][:, 3:6]
            
            # 将真实角度转换为最近的离散值的索引
            angle_options = torch.tensor([30.0, 60.0, 90.0, 120.0, 150.0]).to(pred_angles.device)
            angle_targets = []
            
            for i in range(3):
                # 找到最近的离散角度
                diff = torch.abs(angle_options - true_angles[:, i:i+1])
                angle_idx = diff.argmin(dim=1)
                angle_targets.append(angle_idx)
            
            angle_targets = torch.stack(angle_targets, dim=1)  # [batch, 3]
            
            # 交叉熵损失
            angle_logits = predictions['angle_logits']  # [batch, 3, 5]
            angle_loss = 0
            for i in range(3):
                angle_loss += self.ce_loss(angle_logits[:, i], angle_targets[:, i])
            
            losses['lattice_angle_loss'] = angle_loss / 3 * self.lattice_angle_weight
        else:
            # 连续角度损失（备用）
            pred_angles = predictions['lattice_params'][:, 3:6]
            true_angles = targets['lattice_params'][:, 3:6]
            angle_loss = torch.abs(pred_angles - true_angles).mean()
            losses['lattice_angle_loss'] = angle_loss * self.lattice_angle_weight
        
        # 3. 晶系类型损失 - 移除，不作为损失函数的一部分
        # 晶系类型应该从晶格参数自然得出，而不是单独预测
        # if 'lattice_type_logits' in predictions:
        #     # 根据晶格参数推断晶系
        #     true_lattice_type = self._infer_lattice_type(targets['lattice_params'])
        #     lattice_type_loss = self.ce_loss(
        #         predictions['lattice_type_logits'], 
        #         true_lattice_type
        #     )
        #     losses['lattice_type_loss'] = lattice_type_loss * self.lattice_type_weight
        
        # 4. 原子位置损失
        pred_positions = predictions['positions']
        true_positions = targets['positions']
        atom_mask = targets['atom_mask']
        
        # 只计算有效原子的损失
        mask_3d = atom_mask.unsqueeze(-1).expand_as(pred_positions)
        
        if mask_3d.any():
            # 使用周期边界条件（分数坐标在[0,1]内）
            pos_diff = self._periodic_distance(pred_positions, true_positions)
            pos_loss = (pos_diff * mask_3d).sum() / mask_3d.sum()
            losses['position_loss'] = pos_loss * self.position_weight
        
        # 5. 物理约束损失
        constraint_loss = self._compute_constraint_loss(
            pred_positions, atom_mask, predictions['lattice_params']
        )
        losses['constraint_loss'] = constraint_loss * self.constraint_weight
        
        # 6. 空间群损失（如果需要）
        if 'space_group' in predictions and 'space_group' in targets:
            sg_target = targets['space_group'].squeeze(-1)
            sg_loss = self.ce_loss(predictions['space_group'], sg_target)
            losses['space_group_loss'] = sg_loss * self.space_group_weight
        
        # 总损失
        total_loss = sum(losses.values())
        losses['total_loss'] = total_loss
        
        return losses
    
    def _periodic_distance(self, pos1: torch.Tensor, pos2: torch.Tensor) -> torch.Tensor:
        """计算周期边界条件下的距离"""
        diff = torch.abs(pos1 - pos2)
        # 考虑周期性边界
        diff = torch.min(diff, 1.0 - diff)
        return diff
    
    def _infer_lattice_type(self, lattice_params: torch.Tensor) -> torch.Tensor:
        """根据晶格参数推断晶系类型"""
        batch_size = lattice_params.shape[0]
        lattice_types = torch.zeros(batch_size, dtype=torch.long).to(lattice_params.device)
        
        a, b, c = lattice_params[:, 0], lattice_params[:, 1], lattice_params[:, 2]
        alpha, beta, gamma = lattice_params[:, 3], lattice_params[:, 4], lattice_params[:, 5]
        
        # 容差
        length_tol = 0.1
        angle_tol = 2.0
        
        for i in range(batch_size):
            # 立方晶系: a=b=c, α=β=γ=90°
            if (torch.abs(a[i] - b[i]) < length_tol and 
                torch.abs(b[i] - c[i]) < length_tol and
                torch.abs(alpha[i] - 90) < angle_tol and
                torch.abs(beta[i] - 90) < angle_tol and
                torch.abs(gamma[i] - 90) < angle_tol):
                lattice_types[i] = 0
            # 四方晶系: a=b≠c, α=β=γ=90°
            elif (torch.abs(a[i] - b[i]) < length_tol and
                  torch.abs(a[i] - c[i]) > length_tol and
                  torch.abs(alpha[i] - 90) < angle_tol and
                  torch.abs(beta[i] - 90) < angle_tol and
                  torch.abs(gamma[i] - 90) < angle_tol):
                lattice_types[i] = 1
            # 六方晶系: a=b≠c, α=β=90°, γ=120°
            elif (torch.abs(a[i] - b[i]) < length_tol and
                  torch.abs(a[i] - c[i]) > length_tol and
                  torch.abs(alpha[i] - 90) < angle_tol and
                  torch.abs(beta[i] - 90) < angle_tol and
                  torch.abs(gamma[i] - 120) < angle_tol):
                lattice_types[i] = 2
            # 正交晶系: a≠b≠c, α=β=γ=90°
            elif (torch.abs(alpha[i] - 90) < angle_tol and
                  torch.abs(beta[i] - 90) < angle_tol and
                  torch.abs(gamma[i] - 90) < angle_tol):
                lattice_types[i] = 3
            # 其他晶系
            else:
                lattice_types[i] = 4  # 简化为"其他"
        
        return lattice_types
    
    def _compute_constraint_loss(self, positions: torch.Tensor, 
                                atom_mask: torch.Tensor,
                                lattice_params: torch.Tensor) -> torch.Tensor:
        """计算物理约束损失"""
        batch_size = positions.shape[0]
        total_loss = 0.0
        
        for b in range(batch_size):
            valid_atoms = atom_mask[b].nonzero().squeeze(-1)
            if len(valid_atoms) > 1:
                pos = positions[b, valid_atoms]  # [n_atoms, 3]
                
                # 转换分数坐标到笛卡尔坐标
                cart_pos = self._frac_to_cart(pos, lattice_params[b])
                
                # 计算原子间距离
                dist_matrix = torch.cdist(cart_pos, cart_pos)
                
                # 排除对角线
                mask = ~torch.eye(len(valid_atoms), dtype=torch.bool, device=dist_matrix.device)
                distances = dist_matrix[mask]
                
                # 惩罚太近的原子
                too_close = F.relu(self.min_distance - distances)
                total_loss += too_close.mean()
        
        return total_loss / batch_size
    
    def _frac_to_cart(self, frac_coords: torch.Tensor, lattice_params: torch.Tensor) -> torch.Tensor:
        """分数坐标转笛卡尔坐标"""
        a, b, c = lattice_params[0], lattice_params[1], lattice_params[2]
        alpha, beta, gamma = lattice_params[3], lattice_params[4], lattice_params[5]
        
        # 转换角度到弧度
        alpha_rad = alpha * torch.pi / 180
        beta_rad = beta * torch.pi / 180
        gamma_rad = gamma * torch.pi / 180
        
        # 构建晶格矩阵
        cos_alpha = torch.cos(alpha_rad)
        cos_beta = torch.cos(beta_rad)
        cos_gamma = torch.cos(gamma_rad)
        sin_gamma = torch.sin(gamma_rad)
        
        # 晶格向量
        v1 = a
        v2 = b * cos_gamma
        v3 = b * sin_gamma
        v4 = c * cos_beta
        v5 = c * (cos_alpha - cos_beta * cos_gamma) / sin_gamma
        v6 = torch.sqrt(c**2 - v4**2 - v5**2)
        
        # 晶格矩阵
        lattice_matrix = torch.tensor([
            [v1, 0, 0],
            [v2, v3, 0],
            [v4, v5, v6]
        ], device=frac_coords.device).T
        
        # 转换坐标
        cart_coords = torch.matmul(frac_coords, lattice_matrix.T)
        
        return cart_coords