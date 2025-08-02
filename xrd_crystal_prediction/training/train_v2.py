#!/usr/bin/env python
"""
使用改进架构的训练脚本
- 原子类型作为输入
- 考虑氧化态
- 晶格对称性约束
- 角度离散化
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
import numpy as np
import json
import time
import os
from datetime import datetime
from pathlib import Path

from models.competition_dataset_v2 import CompetitionDatasetV2, collate_fn_v2
from models.crysformer_v2 import CrysformerV2
from models.crystal_loss_v2 import CrystalLossV2


def calculate_metrics(pred, target):
    """计算评估指标"""
    with torch.no_grad():
        metrics = {}
        
        # 晶格长度MAE
        pred_lengths = pred['lattice_params'][:, :3]
        true_lengths = target['lattice_params'][:, :3]
        metrics['lattice_length_mae'] = torch.abs(pred_lengths - true_lengths).mean().item()
        
        # 晶格角度误差
        pred_angles = pred['lattice_params'][:, 3:6]
        true_angles = target['lattice_params'][:, 3:6]
        metrics['lattice_angle_mae'] = torch.abs(pred_angles - true_angles).mean().item()
        
        # 位置RMSE（只计算有效原子）
        mask = target['atom_mask']
        if mask.any():
            # 考虑周期边界条件
            pos_diff = torch.abs(pred['positions'] - target['positions'])
            pos_diff = torch.min(pos_diff, 1.0 - pos_diff)  # 周期边界
            pos_diff = pos_diff * mask.unsqueeze(-1).float()
            pos_rmse = torch.sqrt((pos_diff ** 2).sum() / mask.sum())
            metrics['position_rmse'] = pos_rmse.item()
        else:
            metrics['position_rmse'] = 0.0
        
        # 如果有晶系预测
        if 'lattice_type_logits' in pred:
            # 根据晶格参数推断真实晶系
            true_type = infer_lattice_type(target['lattice_params'])
            pred_type = pred['lattice_type_logits'].argmax(dim=1)
            metrics['lattice_type_acc'] = (pred_type == true_type).float().mean().item()
        
        return metrics


def infer_lattice_type(lattice_params):
    """根据晶格参数推断晶系"""
    batch_size = lattice_params.shape[0]
    lattice_types = torch.zeros(batch_size, dtype=torch.long).to(lattice_params.device)
    
    a, b, c = lattice_params[:, 0], lattice_params[:, 1], lattice_params[:, 2]
    alpha, beta, gamma = lattice_params[:, 3], lattice_params[:, 4], lattice_params[:, 5]
    
    # 容差
    length_tol = 0.1
    angle_tol = 2.0
    
    for i in range(batch_size):
        # 简化的晶系判断
        if (torch.abs(a[i] - b[i]) < length_tol and 
            torch.abs(b[i] - c[i]) < length_tol and
            torch.all(torch.abs(lattice_params[i, 3:6] - 90) < angle_tol)):
            lattice_types[i] = 0  # 立方
        elif (torch.abs(a[i] - b[i]) < length_tol and
              torch.abs(gamma[i] - 120) < angle_tol):
            lattice_types[i] = 2  # 六方
        else:
            lattice_types[i] = 4  # 其他
    
    return lattice_types


def train_epoch(model, train_loader, criterion, optimizer, scaler, device):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    all_metrics = []
    
    for batch_idx, batch in enumerate(train_loader):
        # 移动到设备
        pxrd = batch['pxrd'].to(device)
        atom_counts = batch['atom_counts'].to(device)
        atom_types = batch['atom_types'].to(device)
        oxidation_states = batch['oxidation_states'].to(device)
        atom_mask = batch['atom_mask'].to(device)
        
        # 目标
        targets = {
            'lattice_params': batch['lattice_params'].to(device),
            'positions': batch['positions'].to(device),
            'atom_mask': atom_mask
        }
        
        # 前向传播
        with autocast():
            outputs = model(pxrd, atom_counts, oxidation_states, atom_types, atom_mask)
            loss_dict = criterion(outputs, targets)
            loss = loss_dict['total_loss']
        
        # 检查NaN
        if torch.isnan(loss) or torch.isinf(loss):
            print(f"Warning: NaN/Inf loss at batch {batch_idx}")
            continue
        
        # 反向传播
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        
        # 梯度裁剪
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        scaler.step(optimizer)
        scaler.update()
        
        # 记录指标
        total_loss += loss.item()
        metrics = calculate_metrics(outputs, targets)
        all_metrics.append(metrics)
        
        if batch_idx % 50 == 0:
            loss_str = ", ".join([f"{k}={v:.4f}" for k, v in loss_dict.items() if k != 'total_loss'])
            print(f"  Batch {batch_idx}/{len(train_loader)}: "
                  f"Loss={loss.item():.4f} ({loss_str}), "
                  f"Grad={grad_norm:.3f}")
    
    # 平均指标
    avg_loss = total_loss / len(train_loader)
    avg_metrics = {
        key: np.mean([m[key] for m in all_metrics])
        for key in all_metrics[0].keys()
    }
    
    return avg_loss, avg_metrics


def validate(model, val_loader, criterion, device):
    """验证"""
    model.eval()
    total_loss = 0
    all_metrics = []
    
    with torch.no_grad():
        for batch in val_loader:
            # 移动到设备
            pxrd = batch['pxrd'].to(device)
            atom_counts = batch['atom_counts'].to(device)
            atom_types = batch['atom_types'].to(device)
            oxidation_states = batch['oxidation_states'].to(device)
            atom_mask = batch['atom_mask'].to(device)
            
            # 目标
            targets = {
                'lattice_params': batch['lattice_params'].to(device),
                'positions': batch['positions'].to(device),
                'atom_mask': atom_mask
            }
            
            # 前向传播
            outputs = model(pxrd, atom_counts, oxidation_states, atom_types, atom_mask)
            loss_dict = criterion(outputs, targets)
            loss = loss_dict['total_loss']
            
            if not torch.isnan(loss):
                total_loss += loss.item()
                metrics = calculate_metrics(outputs, targets)
                all_metrics.append(metrics)
    
    avg_loss = total_loss / len(val_loader)
    avg_metrics = {
        key: np.mean([m[key] for m in all_metrics])
        for key in all_metrics[0].keys()
    }
    
    return avg_loss, avg_metrics


def main():
    # 配置
    config = {
        # 模型
        'pxrd_dim': 4000,
        'hidden_dim': 256,
        'dropout': 0.1,
        
        # 训练
        'batch_size': 16,
        'learning_rate': 1e-4,
        'weight_decay': 1e-4,
        'num_epochs': 100,
        'warmup_epochs': 5,
        
        # 损失权重
        'lattice_length_weight': 1.0,
        'lattice_angle_weight': 1.0,
        'lattice_type_weight': 0.5,
        'position_weight': 2.0,
        'constraint_weight': 0.1,
        'space_group_weight': 0.1,
        
        # 数据
        'train_dir': 'competition_format/train',
        'val_dir': 'competition_format/val',
        'augment': True,
        'noise_level': 0.01,
    }
    
    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 创建数据集
    print("Loading datasets...")
    train_dataset = CompetitionDatasetV2(
        data_dir=config['train_dir'],
        augment=config['augment'],
        noise_level=config['noise_level']
    )
    
    val_dataset = CompetitionDatasetV2(
        data_dir=config['val_dir'],
        augment=False
    )
    
    # 数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=4,
        collate_fn=collate_fn_v2,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=4,
        collate_fn=collate_fn_v2,
        pin_memory=True
    )
    
    # 创建模型
    print("Creating model...")
    model = CrysformerV2(
        pxrd_dim=config['pxrd_dim'],
        hidden_dim=config['hidden_dim'],
        dropout=config['dropout']
    ).to(device)
    
    # 参数统计
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {num_params/1e6:.2f}M")
    
    # 损失函数
    loss_config = {
        'lattice_length_weight': config['lattice_length_weight'],
        'lattice_angle_weight': config['lattice_angle_weight'],
        'lattice_type_weight': config['lattice_type_weight'],
        'position_weight': config['position_weight'],
        'constraint_weight': config['constraint_weight'],
        'space_group_weight': config['space_group_weight'],
    }
    criterion = CrystalLossV2(loss_config)
    
    # 优化器
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config['weight_decay']
    )
    
    # 学习率调度器
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=config['learning_rate'],
        epochs=config['num_epochs'],
        steps_per_epoch=len(train_loader),
        pct_start=config['warmup_epochs'] / config['num_epochs']
    )
    
    # 混合精度
    scaler = GradScaler()
    
    # 训练循环
    best_val_loss = float('inf')
    checkpoint_dir = f"checkpoints_v2_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # 保存配置
    with open(os.path.join(checkpoint_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"\nStarting training for {config['num_epochs']} epochs...")
    print("Model improvements:")
    print("- Atom types and counts as input (not predicted)")
    print("- Oxidation state information utilized")
    print("- Lattice symmetry constraints")
    print("- Discrete angle prediction")
    print("- Physical constraints on atomic positions\n")
    
    for epoch in range(config['num_epochs']):
        print(f"\n{'='*50}")
        print(f"Epoch {epoch+1}/{config['num_epochs']}")
        print(f"LR: {scheduler.get_last_lr()[0]:.6f}")
        
        # 训练
        start_time = time.time()
        train_loss, train_metrics = train_epoch(
            model, train_loader, criterion, optimizer, scaler, device
        )
        scheduler.step()
        train_time = time.time() - start_time
        
        print(f"\nTrain - Loss: {train_loss:.4f}, Time: {train_time:.1f}s")
        for key, value in train_metrics.items():
            print(f"  {key}: {value:.4f}")
        
        # 验证
        start_time = time.time()
        val_loss, val_metrics = validate(model, val_loader, criterion, device)
        val_time = time.time() - start_time
        
        print(f"\nVal - Loss: {val_loss:.4f}, Time: {val_time:.1f}s")
        for key, value in val_metrics.items():
            print(f"  {key}: {value:.4f}")
        
        # 保存最佳模型（基于晶格长度MAE）
        if val_metrics['lattice_length_mae'] < best_val_loss:
            best_val_loss = val_metrics['lattice_length_mae']
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'scaler_state_dict': scaler.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
                'train_metrics': train_metrics,
                'val_metrics': val_metrics,
                'config': config
            }
            torch.save(checkpoint, os.path.join(checkpoint_dir, 'best_model.pt'))
            print(f"  → Saved best model (lattice_length_mae: {val_metrics['lattice_length_mae']:.4f})")
    
    print(f"\nTraining completed! Best lattice length MAE: {best_val_loss:.4f}")
    print(f"Checkpoints saved to: {checkpoint_dir}")


if __name__ == "__main__":
    main()