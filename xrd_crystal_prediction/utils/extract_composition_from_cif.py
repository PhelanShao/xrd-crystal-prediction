#!/usr/bin/env python
"""
从CIF文件中提取化学成分信息，生成composition.json格式
包括原子类型/数量和氧化态信息
"""

import pandas as pd
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple
from collections import defaultdict
import argparse


def parse_cif_composition(cif_str: str) -> Tuple[Dict[str, int], Dict[str, float]]:
    """
    从CIF字符串中提取化学成分和氧化态信息
    
    Returns:
        element_counts: 元素计数 {'Ca': 6, 'C': 6, 'O': 18}
        oxidation_states: 氧化态 {'Ca': 2.0, 'C': 4.0, 'O': -2.0}
    """
    element_counts = {}
    oxidation_states = {}
    
    # 提取化学式总和
    formula_match = re.search(r"_chemical_formula_sum\s+'([^']+)'", cif_str)
    if formula_match:
        formula = formula_match.group(1)
        # 解析如 'Ca6 C6 O18' 格式
        parts = formula.split()
        for part in parts:
            match = re.match(r'([A-Z][a-z]?)(\d*)', part)
            if match:
                element = match.group(1)
                count = int(match.group(2)) if match.group(2) else 1
                element_counts[element] = count
    
    # 提取氧化态信息
    lines = cif_str.split('\n')
    in_oxidation_section = False
    
    for i, line in enumerate(lines):
        if '_atom_type_oxidation_number' in line:
            in_oxidation_section = True
            continue
        
        if in_oxidation_section:
            if line.strip() and not line.startswith('_') and not line.startswith('loop_'):
                parts = line.split()
                if len(parts) >= 2:
                    # 格式如: Ca2+ 2.0
                    element_with_charge = parts[0]
                    oxidation = float(parts[1])
                    
                    # 提取元素符号（去除电荷符号）
                    element = re.match(r'([A-Z][a-z]?)', element_with_charge).group(1)
                    oxidation_states[element] = oxidation
            elif line.startswith('loop_') or line.startswith('_'):
                in_oxidation_section = False
    
    return element_counts, oxidation_states


def format_composition_json(element_counts: Dict[str, int], 
                          oxidation_states: Dict[str, float]) -> List[str]:
    """
    格式化成composition.json的格式
    
    第一行：总化学式 (例如 "Ca6 C6 O18")
    第二行：简化的中性化合物单元 (例如 "C2 Ca2 O6")
    """
    # 第一行：总化学式
    total_formula_parts = []
    for element, count in sorted(element_counts.items()):
        if count == 1:
            total_formula_parts.append(element)
        else:
            total_formula_parts.append(f"{element}{count}")
    total_formula = " ".join(total_formula_parts)
    
    # 第二行：找到最简化的中性化合物单元
    # 首先计算总电荷是否平衡
    total_charge = 0
    for element, count in element_counts.items():
        if element in oxidation_states:
            total_charge += oxidation_states[element] * count
    
    # 找到最大公约数来简化
    from math import gcd
    from functools import reduce
    counts = list(element_counts.values())
    if counts:
        divisor = reduce(gcd, counts)
        
        # 创建简化的化学式
        simplified_parts = []
        for element, count in sorted(element_counts.items()):
            simplified_count = count // divisor
            if simplified_count == 1:
                simplified_parts.append(element)
            else:
                simplified_parts.append(f"{element}{simplified_count}")
        simplified_formula = " ".join(simplified_parts)
    else:
        simplified_formula = total_formula
    
    return [total_formula, simplified_formula]


def process_dataset(data_dir: str, output_dir: str):
    """处理数据集，提取composition信息"""
    data_path = Path(data_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 读取ground truth CSV
    gt_path = data_path / 'ground_truth.csv'
    if not gt_path.exists():
        print(f"Error: {gt_path} not found")
        return
    
    print(f"Reading {gt_path}...")
    gt_df = pd.read_csv(gt_path)
    
    # 用于存储所有composition数据
    all_compositions = {}
    
    # 处理每个样本
    print(f"Processing {len(gt_df)} samples...")
    for idx, row in gt_df.iterrows():
        sample_id = row['ID']
        cif_str = row['cif']
        
        try:
            # 提取成分和氧化态
            element_counts, oxidation_states = parse_cif_composition(cif_str)
            
            if element_counts:
                # 格式化成composition.json格式
                composition_lines = format_composition_json(element_counts, oxidation_states)
                all_compositions[sample_id] = {
                    "composition": composition_lines
                }
                
                if idx % 1000 == 0:
                    print(f"  Processed {idx}/{len(gt_df)} samples...")
                    print(f"    Example ({sample_id}): {composition_lines}")
        
        except Exception as e:
            print(f"Error processing {sample_id}: {e}")
            continue
    
    # 保存composition.json
    output_file = output_path / 'composition.json'
    with open(output_file, 'w') as f:
        json.dump(all_compositions, f, indent=2)
    
    print(f"\nSaved {len(all_compositions)} compositions to {output_file}")
    
    # 显示一些统计信息
    if all_compositions:
        # 统计元素分布
        element_stats = defaultdict(int)
        oxidation_stats = defaultdict(set)
        
        for comp_data in all_compositions.values():
            if 'composition' in comp_data and len(comp_data['composition']) > 0:
                # 解析第一行获取元素
                formula = comp_data['composition'][0]
                parts = formula.split()
                for part in parts:
                    match = re.match(r'([A-Z][a-z]?)(\d*)', part)
                    if match:
                        element = match.group(1)
                        element_stats[element] += 1
                
                # 从第二行获取氧化态信息（如果有）
                if len(comp_data['composition']) > 1:
                    ox_formula = comp_data['composition'][1]
                    ox_parts = ox_formula.split()
                    for part in ox_parts:
                        match = re.match(r'([A-Z][a-z]?)(\d*)', part)
                        if match:
                            element = match.group(1)
                            # 这里我们需要从原始CIF中获取氧化态，暂时跳过
        
        print(f"\nElement distribution:")
        for element, count in sorted(element_stats.items(), key=lambda x: -x[1])[:10]:
            print(f"  {element}: {count} samples")


def main():
    parser = argparse.ArgumentParser(description='Extract composition from CIF files')
    parser.add_argument('--data-dir', type=str, default='processed_data/train',
                       help='Directory containing ground_truth.csv')
    parser.add_argument('--output-dir', type=str, default='competition_format/train',
                       help='Output directory for composition.json')
    
    args = parser.parse_args()
    
    process_dataset(args.data_dir, args.output_dir)
    
    # 处理验证集
    val_data_dir = args.data_dir.replace('train', 'val')
    val_output_dir = args.output_dir.replace('train', 'val')
    if Path(val_data_dir).exists():
        print(f"\n{'='*50}")
        print("Processing validation set...")
        process_dataset(val_data_dir, val_output_dir)


if __name__ == "__main__":
    main()