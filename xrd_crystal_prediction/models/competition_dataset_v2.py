"""
改进的竞赛数据集，正确解析化学成分和氧化态信息
"""

import torch
from torch.utils.data import Dataset
import numpy as np
import pandas as pd
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import re
import warnings
warnings.filterwarnings("ignore")
from .cif_parser import parse_cif_string


class CompetitionDatasetV2(Dataset):
    """
    改进的数据集：
    1. 正确解析化学成分（原子类型和数量）
    2. 提取氧化态信息
    3. 原子类型作为输入而非预测目标
    """
    
    def __init__(self,
                 data_dir: str,
                 augment: bool = False,
                 noise_level: float = 0.02,
                 max_atoms: int = 100,
                 pxrd_dim: int = 4000):
        
        self.data_dir = Path(data_dir)
        self.augment = augment
        self.noise_level = noise_level
        self.max_atoms = max_atoms
        self.pxrd_dim = pxrd_dim
        
        # 加载数据
        with open(self.data_dir / 'composition.json', 'r') as f:
            self.composition_data = json.load(f)
        
        self.id_mapping = pd.read_csv(self.data_dir / 'id_mapping.csv')
        
        # 加载ground truth（如果有）
        self.ground_truth = None
        gt_path = self.data_dir / 'ground_truth.csv'
        if gt_path.exists():
            self.ground_truth = pd.read_csv(gt_path)
        
        # 获取PXRD文件列表
        self.pattern_dir = self.data_dir / 'pattern'
        self.pattern_files = sorted(list(self.pattern_dir.glob('*.xy')))
        
        # 元素映射
        self.element_to_idx = self._create_element_mapping()
        self.num_elements = len(self.element_to_idx)
        
        # 氧化态映射
        self.oxidation_states = self._create_oxidation_mapping()
        
        print(f"Loaded {len(self.pattern_files)} samples from {data_dir}")
    
    def _create_element_mapping(self) -> Dict[str, int]:
        """创建元素到索引的映射"""
        elements = ['H', 'He', 'Li', 'Be', 'B', 'C', 'N', 'O', 'F', 'Ne',
                   'Na', 'Mg', 'Al', 'Si', 'P', 'S', 'Cl', 'Ar', 'K', 'Ca',
                   'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn',
                   'Ga', 'Ge', 'As', 'Se', 'Br', 'Kr', 'Rb', 'Sr', 'Y', 'Zr',
                   'Nb', 'Mo', 'Tc', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd', 'In', 'Sn',
                   'Sb', 'Te', 'I', 'Xe', 'Cs', 'Ba', 'La', 'Ce', 'Pr', 'Nd',
                   'Pm', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb',
                   'Lu', 'Hf', 'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt', 'Au', 'Hg',
                   'Tl', 'Pb', 'Bi', 'Po', 'At', 'Rn', 'Fr', 'Ra', 'Ac', 'Th',
                   'Pa', 'U', 'Np', 'Pu', 'Am', 'Cm', 'Bk', 'Cf', 'Es', 'Fm']
        
        return {elem: i for i, elem in enumerate(elements)}
    
    def _create_oxidation_mapping(self) -> Dict[str, float]:
        """常见元素的氧化态"""
        # 更完整的氧化态映射
        return {
            # 碱金属 (1族)
            'H': 1.0, 'Li': 1.0, 'Na': 1.0, 'K': 1.0, 'Rb': 1.0, 'Cs': 1.0, 'Fr': 1.0,
            # 碱土金属 (2族)
            'Be': 2.0, 'Mg': 2.0, 'Ca': 2.0, 'Sr': 2.0, 'Ba': 2.0, 'Ra': 2.0,
            # 过渡金属
            'Sc': 3.0, 'Y': 3.0, 'La': 3.0,
            'Ti': 4.0, 'Zr': 4.0, 'Hf': 4.0,
            'V': 5.0, 'Nb': 5.0, 'Ta': 5.0,
            'Cr': 3.0, 'Mo': 6.0, 'W': 6.0,
            'Mn': 2.0, 'Tc': 7.0, 'Re': 7.0,
            'Fe': 2.0, 'Ru': 4.0, 'Os': 4.0,
            'Co': 2.0, 'Rh': 3.0, 'Ir': 4.0,
            'Ni': 2.0, 'Pd': 2.0, 'Pt': 2.0,
            'Cu': 2.0, 'Ag': 1.0, 'Au': 3.0,
            'Zn': 2.0, 'Cd': 2.0, 'Hg': 2.0,
            # 主族元素
            'B': 3.0, 'Al': 3.0, 'Ga': 3.0, 'In': 3.0, 'Tl': 3.0,
            'C': 4.0, 'Si': 4.0, 'Ge': 4.0, 'Sn': 4.0, 'Pb': 2.0,
            'N': -3.0, 'P': -3.0, 'As': -3.0, 'Sb': 3.0, 'Bi': 3.0,
            'O': -2.0, 'S': -2.0, 'Se': -2.0, 'Te': -2.0, 'Po': 4.0,
            'F': -1.0, 'Cl': -1.0, 'Br': -1.0, 'I': -1.0, 'At': -1.0,
            # 稀土元素 (镧系)
            'Ce': 3.0, 'Pr': 3.0, 'Nd': 3.0, 'Pm': 3.0, 'Sm': 3.0,
            'Eu': 2.0, 'Gd': 3.0, 'Tb': 3.0, 'Dy': 3.0, 'Ho': 3.0,
            'Er': 3.0, 'Tm': 3.0, 'Yb': 3.0, 'Lu': 3.0,
            # 锕系
            'Ac': 3.0, 'Th': 4.0, 'Pa': 5.0, 'U': 6.0, 'Np': 5.0,
            'Pu': 4.0, 'Am': 3.0, 'Cm': 3.0, 'Bk': 3.0, 'Cf': 3.0,
        }
    
    def __len__(self) -> int:
        return len(self.pattern_files)
    
    def _load_xy_file(self, filepath: Path) -> Tuple[np.ndarray, np.ndarray]:
        """加载.xy PXRD文件"""
        data = np.loadtxt(filepath)
        angles = data[:, 0]
        intensities = data[:, 1]
        return angles, intensities
    
    def _process_pxrd(self, angles: np.ndarray, intensities: np.ndarray) -> torch.Tensor:
        """处理PXRD图谱到固定维度张量"""
        if intensities.max() > 0:
            intensities = intensities / intensities.max()
        
        # 插值到固定网格
        angle_grid = np.linspace(10, 90, self.pxrd_dim)
        pxrd_interp = np.interp(angle_grid, angles, intensities)
        
        # 数据增强
        if self.augment:
            noise = np.random.normal(0, self.noise_level, self.pxrd_dim)
            pxrd_interp = np.clip(pxrd_interp + noise, 0, 1)
            
            scale = np.random.uniform(0.8, 1.2)
            pxrd_interp = np.clip(pxrd_interp * scale, 0, 1)
        
        return torch.FloatTensor(pxrd_interp)
    
    def _parse_composition(self, composition_data: Dict) -> Tuple[Dict[str, int], Dict[str, float]]:
        """
        解析化学成分，返回元素计数和氧化态
        
        Args:
            composition_data: 包含两行的字典
                - 第一行：总化学式 (e.g., "Ca6 C6 O18")
                - 第二行：氧化态信息 (e.g., "C2 Ca2 O6")
        """
        if 'composition' not in composition_data or len(composition_data['composition']) < 2:
            return {}, {}
        
        # 解析第一行：元素和数量
        total_formula = composition_data['composition'][0]
        element_counts = self._parse_formula(total_formula)
        
        # 解析第二行：氧化态信息（如果有）
        oxidation_info = {}
        if len(composition_data['composition']) > 1:
            oxidation_formula = composition_data['composition'][1]
            oxidation_counts = self._parse_formula(oxidation_formula)
            # 这里简化处理，使用预定义的氧化态
            for element in oxidation_counts:
                if element in self.oxidation_states:
                    oxidation_info[element] = self.oxidation_states[element]
        
        # 如果没有氧化态信息，使用默认值
        for element in element_counts:
            if element not in oxidation_info and element in self.oxidation_states:
                oxidation_info[element] = self.oxidation_states[element]
        
        return element_counts, oxidation_info
    
    def _parse_formula(self, formula: str) -> Dict[str, int]:
        """解析化学式到元素计数"""
        element_counts = {}
        
        # 处理类似 "Ca6 C6 O18" 的格式
        parts = formula.split()
        for part in parts:
            match = re.match(r'([A-Z][a-z]?)(\d*)', part)
            if match:
                element = match.group(1)
                count = match.group(2)
                count = int(count) if count else 1
                element_counts[element] = element_counts.get(element, 0) + count
        
        return element_counts
    
    def _create_atom_arrays(self, element_counts: Dict[str, int], oxidation_info: Dict[str, float]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        创建原子类型、氧化态和掩码数组
        
        Returns:
            atom_types: [max_atoms] 原子类型索引
            oxidation_states: [max_atoms] 氧化态
            atom_mask: [max_atoms] 有效原子掩码
            atom_counts: [num_elements] 每种元素的计数
        """
        atom_types = torch.zeros(self.max_atoms, dtype=torch.long)
        oxidation_states = torch.zeros(self.max_atoms)
        atom_mask = torch.zeros(self.max_atoms, dtype=torch.bool)
        atom_counts = torch.zeros(self.num_elements)
        
        # 填充原子信息
        atom_idx = 0
        for element, count in element_counts.items():
            if element in self.element_to_idx:
                elem_idx = self.element_to_idx[element]
                atom_counts[elem_idx] = count
                
                # 填充每个原子
                for _ in range(count):
                    if atom_idx < self.max_atoms:
                        atom_types[atom_idx] = elem_idx
                        oxidation_states[atom_idx] = oxidation_info.get(element, 0.0)
                        atom_mask[atom_idx] = True
                        atom_idx += 1
        
        return atom_types, oxidation_states, atom_mask, atom_counts
    
    def _get_ground_truth(self, sample_id: str) -> Optional[Dict[str, torch.Tensor]]:
        """获取真实晶体结构（如果有）"""
        if self.ground_truth is None:
            return None
        
        row = self.ground_truth[self.ground_truth['ID'] == sample_id]
        if row.empty:
            return None
        
        row = row.iloc[0]
        
        # 解析CIF字符串
        cif_str = row['cif']
        try:
            ground_truth = parse_cif_string(cif_str, self.max_atoms, self.element_to_idx)
            return ground_truth
        except Exception as e:
            print(f"Error parsing CIF for {sample_id}: {e}")
            return None
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # 获取文件
        pattern_file = self.pattern_files[idx]
        sample_id = pattern_file.stem  # e.g., "A-10000"
        
        # 加载PXRD
        angles, intensities = self._load_xy_file(pattern_file)
        pxrd = self._process_pxrd(angles, intensities)
        
        # 解析成分和氧化态
        composition_data = self.composition_data.get(sample_id, {})
        element_counts, oxidation_info = self._parse_composition(composition_data)
        
        # 创建原子数组
        atom_types, oxidation_states, atom_mask, atom_counts = self._create_atom_arrays(element_counts, oxidation_info)
        
        # 创建样本字典
        sample = {
            'id': sample_id,
            'pxrd': pxrd,
            'atom_counts': atom_counts,
            'atom_types': atom_types,
            'oxidation_states': oxidation_states,
            'atom_mask': atom_mask,
        }
        
        # 添加ground truth（如果有）
        ground_truth = self._get_ground_truth(sample_id)
        if ground_truth is not None:
            sample.update({
                'space_group': ground_truth['space_group'],
                'lattice_params': ground_truth['lattice_params'],
                'positions': ground_truth['positions'],
            })
        else:
            # 推理时的占位符
            sample.update({
                'space_group': torch.LongTensor([1]),
                'lattice_params': torch.FloatTensor([5.0, 5.0, 5.0, 90.0, 90.0, 90.0]),
                'positions': torch.zeros(self.max_atoms, 3),
            })
        
        return sample


def collate_fn_v2(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """自定义批处理函数"""
    collated = {}
    
    for key in batch[0].keys():
        if key == 'id':
            collated[key] = [sample[key] for sample in batch]
        else:
            collated[key] = torch.stack([sample[key] for sample in batch])
    
    return collated