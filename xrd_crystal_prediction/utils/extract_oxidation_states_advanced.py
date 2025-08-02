#!/usr/bin/env python
"""
使用高级方法提取或推断氧化态信息
包括：
1. pymatgen的氧化态分析器
2. 基于化学配位的推断
3. 基于常见化合物的规则
"""

import pandas as pd
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple
from collections import defaultdict
import warnings
warnings.filterwarnings("ignore")

# 尝试导入pymatgen
try:
    from pymatgen.core import Structure, Composition
    from pymatgen.analysis.bond_valence import BVAnalyzer
    from pymatgen.core.composition import Composition
    from pymatgen.io.cif import CifParser
    PYMATGEN_AVAILABLE = True
except ImportError:
    print("Warning: pymatgen not available. Will use rule-based approach.")
    PYMATGEN_AVAILABLE = False


def get_oxidation_states_pymatgen(cif_str: str) -> Dict[str, float]:
    """
    使用pymatgen分析氧化态
    """
    if not PYMATGEN_AVAILABLE:
        return {}
    
    try:
        # 创建临时文件
        import tempfile
        with tempfile.NamedTemporaryFile(mode='w', suffix='.cif', delete=False) as f:
            f.write(cif_str)
            temp_path = f.name
        
        # 解析CIF
        parser = CifParser(temp_path)
        structure = parser.get_structures()[0]
        
        # 尝试使用BVAnalyzer
        try:
            bv = BVAnalyzer()
            oxidation_states = bv.get_valences(structure)
            
            # 获取每个元素的平均氧化态
            element_oxidations = {}
            for site, ox_state in zip(structure, oxidation_states):
                element = site.specie.symbol
                if element not in element_oxidations:
                    element_oxidations[element] = []
                element_oxidations[element].append(ox_state)
            
            # 计算平均值
            avg_oxidations = {}
            for element, ox_list in element_oxidations.items():
                avg_oxidations[element] = sum(ox_list) / len(ox_list)
            
            return avg_oxidations
            
        except Exception as e:
            # BVAnalyzer失败，尝试从组成推断
            try:
                comp = structure.composition
                # 尝试猜测氧化态
                ox_states = comp.oxi_state_guesses()
                if ox_states:
                    # 使用第一个猜测
                    first_guess = ox_states[0]
                    return {el.symbol: ox for el, ox in first_guess.items()}
            except:
                pass
        
        # 清理临时文件
        import os
        os.unlink(temp_path)
        
    except Exception as e:
        pass
    
    return {}


def infer_oxidation_states_from_formula(formula: str, element_counts: Dict[str, int]) -> Dict[str, float]:
    """
    基于化学式和常见规则推断氧化态
    """
    oxidation_states = {}
    
    # 常见阴离子的氧化态
    anions = {
        'O': -2.0, 'S': -2.0, 'Se': -2.0, 'Te': -2.0,
        'F': -1.0, 'Cl': -1.0, 'Br': -1.0, 'I': -1.0,
        'N': -3.0, 'P': -3.0, 'As': -3.0
    }
    
    # 常见阳离子的氧化态
    cations = {
        # 碱金属
        'Li': 1.0, 'Na': 1.0, 'K': 1.0, 'Rb': 1.0, 'Cs': 1.0,
        # 碱土金属
        'Be': 2.0, 'Mg': 2.0, 'Ca': 2.0, 'Sr': 2.0, 'Ba': 2.0,
        # 其他常见金属
        'Al': 3.0, 'Ga': 3.0, 'In': 3.0,
        'Zn': 2.0, 'Cd': 2.0,
        'Ag': 1.0,
        # 镧系元素
        'La': 3.0, 'Ce': 3.0, 'Pr': 3.0, 'Nd': 3.0, 'Sm': 3.0,
        'Eu': 3.0, 'Gd': 3.0, 'Tb': 3.0, 'Dy': 3.0, 'Ho': 3.0,
        'Er': 3.0, 'Tm': 3.0, 'Yb': 3.0, 'Lu': 3.0,
        'Y': 3.0, 'Sc': 3.0,
    }
    
    # 先确定阴离子
    total_negative_charge = 0
    anion_count = 0
    for element, count in element_counts.items():
        if element in anions:
            oxidation_states[element] = anions[element]
            total_negative_charge += anions[element] * count
            anion_count += count
    
    # 确定阳离子
    cation_elements = []
    cation_counts = []
    for element, count in element_counts.items():
        if element not in anions:
            cation_elements.append(element)
            cation_counts.append(count)
    
    # 如果只有一种阳离子，计算其氧化态
    if len(cation_elements) == 1:
        element = cation_elements[0]
        count = cation_counts[0]
        ox_state = -total_negative_charge / count
        oxidation_states[element] = round(ox_state, 1)
    else:
        # 多种阳离子，使用常见氧化态
        remaining_charge = -total_negative_charge
        for element in cation_elements:
            if element in cations:
                oxidation_states[element] = cations[element]
                remaining_charge -= cations[element] * element_counts[element]
            else:
                # 过渡金属的默认氧化态
                if element in ['Ti', 'Zr', 'Hf']:
                    oxidation_states[element] = 4.0
                elif element in ['V', 'Nb', 'Ta']:
                    oxidation_states[element] = 5.0
                elif element in ['Cr', 'Mo', 'W']:
                    oxidation_states[element] = 6.0
                elif element in ['Mn', 'Tc', 'Re']:
                    oxidation_states[element] = 2.0
                elif element in ['Fe', 'Co', 'Ni']:
                    oxidation_states[element] = 2.0
                elif element in ['Cu']:
                    oxidation_states[element] = 2.0
                elif element in ['Pd', 'Pt']:
                    oxidation_states[element] = 2.0
                elif element in ['Au']:
                    oxidation_states[element] = 3.0
                else:
                    # 默认值
                    oxidation_states[element] = 2.0
    
    return oxidation_states


def extract_oxidation_from_cif_advanced(cif_str: str) -> Tuple[Dict[str, int], Dict[str, float], str]:
    """
    高级CIF氧化态提取
    1. 首先尝试从CIF文件中直接提取
    2. 使用pymatgen分析
    3. 基于化学规则推断
    """
    element_counts = {}
    oxidation_states = {}
    formula_sum = ""
    
    # 1. 提取化学式
    formula_match = re.search(r"_chemical_formula_sum\s+'([^']+)'", cif_str)
    if formula_match:
        formula_sum = formula_match.group(1)
        parts = formula_sum.split()
        for part in parts:
            match = re.match(r'([A-Z][a-z]?)(\d*)', part)
            if match:
                element = match.group(1)
                count = int(match.group(2)) if match.group(2) else 1
                element_counts[element] = count
    
    # 2. 尝试从CIF中提取氧化态（如果有）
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
                    element_with_charge = parts[0]
                    oxidation = float(parts[1])
                    element_match = re.match(r'([A-Z][a-z]?)', element_with_charge)
                    if element_match:
                        element = element_match.group(1)
                        oxidation_states[element] = oxidation
            elif line.startswith('loop_') or line.startswith('_'):
                in_oxidation_section = False
    
    # 3. 如果CIF中没有氧化态，尝试其他方法
    if not oxidation_states and element_counts:
        # 尝试pymatgen
        if PYMATGEN_AVAILABLE:
            pymatgen_ox = get_oxidation_states_pymatgen(cif_str)
            if pymatgen_ox:
                oxidation_states = pymatgen_ox
        
        # 如果还是没有，使用规则推断
        if not oxidation_states:
            oxidation_states = infer_oxidation_states_from_formula(formula_sum, element_counts)
    
    return element_counts, oxidation_states, formula_sum


def process_dataset_advanced(data_dir: str, output_dir: str):
    """处理数据集，使用高级方法提取氧化态"""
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
    
    # 统计信息
    oxidation_found = 0
    oxidation_inferred = 0
    no_oxidation = 0
    
    # 处理每个样本
    print(f"Processing {len(gt_df)} samples...")
    for idx, row in gt_df.iterrows():
        sample_id = row['ID']
        cif_str = row['cif']
        
        try:
            # 提取成分和氧化态
            element_counts, oxidation_states, formula_sum = extract_oxidation_from_cif_advanced(cif_str)
            
            if element_counts:
                # 生成composition条目
                # 第一行：原始化学式
                line1 = formula_sum
                
                # 第二行：根据氧化态分组
                if oxidation_states:
                    # 按氧化态分组元素
                    ox_groups = defaultdict(list)
                    for element, count in element_counts.items():
                        if element in oxidation_states:
                            ox = oxidation_states[element]
                            ox_groups[ox].append((element, count))
                    
                    # 构建第二行
                    line2_parts = []
                    # 先添加阳离子（正氧化态）
                    for ox in sorted([k for k in ox_groups.keys() if k > 0], reverse=True):
                        for element, count in sorted(ox_groups[ox]):
                            if count == 1:
                                line2_parts.append(element)
                            else:
                                line2_parts.append(f"{element}{count}")
                    # 再添加阴离子（负氧化态）
                    for ox in sorted([k for k in ox_groups.keys() if k < 0], reverse=True):
                        for element, count in sorted(ox_groups[ox]):
                            if count == 1:
                                line2_parts.append(element)
                            else:
                                line2_parts.append(f"{element}{count}")
                    
                    line2 = " ".join(line2_parts) if line2_parts else line1
                else:
                    line2 = line1
                
                all_compositions[sample_id] = {
                    "composition": [line1, line2]
                }
                
                # 统计
                if oxidation_states:
                    if any('oxidation' in line for line in cif_str.split('\n')):
                        oxidation_found += 1
                    else:
                        oxidation_inferred += 1
                else:
                    no_oxidation += 1
                
                if idx % 1000 == 0:
                    print(f"  Processed {idx}/{len(gt_df)} samples...")
                    if oxidation_states:
                        print(f"    Example ({sample_id}): {line1} -> {line2}")
                        print(f"    Oxidation states: {oxidation_states}")
        
        except Exception as e:
            print(f"Error processing {sample_id}: {e}")
            continue
    
    # 保存composition.json
    output_file = output_path / 'composition.json'
    with open(output_file, 'w') as f:
        json.dump(all_compositions, f, indent=2)
    
    print(f"\nSaved {len(all_compositions)} compositions to {output_file}")
    print(f"Statistics:")
    print(f"  Found in CIF: {oxidation_found}")
    print(f"  Inferred: {oxidation_inferred}")
    print(f"  No oxidation states: {no_oxidation}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Extract composition with advanced oxidation state inference')
    parser.add_argument('--data-dir', type=str, default='competition_format/train',
                       help='Directory containing ground_truth.csv')
    parser.add_argument('--output-dir', type=str, default='competition_format_v3/train',
                       help='Output directory for composition.json')
    
    args = parser.parse_args()
    
    # 检查pymatgen
    if PYMATGEN_AVAILABLE:
        print("Using pymatgen for oxidation state analysis")
    else:
        print("pymatgen not available, using rule-based inference")
    
    # 处理数据集
    process_dataset_advanced(args.data_dir, args.output_dir)
    
    # 处理验证集和测试集
    for split in ['val', 'test']:
        split_data_dir = args.data_dir.replace('train', split)
        split_output_dir = args.output_dir.replace('train', split)
        if Path(split_data_dir).exists():
            print(f"\n{'='*50}")
            print(f"Processing {split} set...")
            process_dataset_advanced(split_data_dir, split_output_dir)


if __name__ == "__main__":
    main()