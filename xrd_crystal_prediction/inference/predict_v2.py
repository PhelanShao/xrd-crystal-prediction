#!/usr/bin/env python
"""
Crystal structure prediction inference script for CrysformerV2
"""

import os
import sys
import json
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple
import argparse

# Add models directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from models.crysformer_v2 import CrysformerV2
from models.competition_dataset_v2 import CompetitionDatasetV2, collate_crystal_batch


def load_model(checkpoint_path: str, config: Dict) -> CrysformerV2:
    """Load trained model from checkpoint"""
    model = CrysformerV2(
        pxrd_dim=config['pxrd_dim'],
        atom_features=config['atom_features'],
        hidden_dim=config['hidden_dim'],
        num_layers=config['num_layers'],
        num_heads=config['num_heads'],
        dropout=config['dropout'],
        num_atom_types=config['num_atom_types'],
        max_atoms=config['max_atoms']
    )
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    return model


def predict_structure(
    model: CrysformerV2,
    composition_path: str,
    pxrd_path: str,
    sample_id: str,
    device: torch.device
) -> Dict:
    """Predict crystal structure for a single sample"""
    
    # Load composition
    with open(composition_path, 'r') as f:
        comp_data = json.load(f)
    
    if sample_id not in comp_data:
        raise ValueError(f"Sample {sample_id} not found in composition file")
    
    comp_info = comp_data[sample_id]['composition']
    
    # Parse composition
    elements = []
    counts = []
    oxidation_states = []
    
    # First line: element counts
    parts = comp_info[0].split()
    for part in parts:
        import re
        match = re.match(r'([A-Z][a-z]?)(\d*)', part)
        if match:
            element = match.group(1)
            count = int(match.group(2)) if match.group(2) else 1
            elements.append(element)
            counts.append(count)
    
    # Get oxidation states from mapping
    oxidation_mapping = {
        'H': 1.0, 'Li': 1.0, 'Na': 1.0, 'K': 1.0, 'Rb': 1.0, 'Cs': 1.0,
        'Be': 2.0, 'Mg': 2.0, 'Ca': 2.0, 'Sr': 2.0, 'Ba': 2.0,
        'B': 3.0, 'Al': 3.0, 'Ga': 3.0, 'In': 3.0,
        'C': 4.0, 'Si': 4.0, 'Ge': 4.0, 'Sn': 4.0, 'Pb': 4.0,
        'N': -3.0, 'P': -3.0, 'As': 3.0, 'Sb': 3.0, 'Bi': 3.0,
        'O': -2.0, 'S': -2.0, 'Se': -2.0, 'Te': -2.0,
        'F': -1.0, 'Cl': -1.0, 'Br': -1.0, 'I': -1.0,
        'Ti': 4.0, 'Zr': 4.0, 'Hf': 4.0,
        'V': 5.0, 'Nb': 5.0, 'Ta': 5.0,
        'Cr': 3.0, 'Mo': 6.0, 'W': 6.0,
        'Mn': 2.0, 'Fe': 3.0, 'Co': 2.0, 'Ni': 2.0,
        'Cu': 2.0, 'Ag': 1.0, 'Au': 3.0,
        'Zn': 2.0, 'Cd': 2.0, 'Hg': 2.0,
        'La': 3.0, 'Ce': 3.0, 'Pr': 3.0, 'Nd': 3.0, 'Sm': 3.0,
        'Eu': 3.0, 'Gd': 3.0, 'Tb': 3.0, 'Dy': 3.0, 'Ho': 3.0,
        'Er': 3.0, 'Tm': 3.0, 'Yb': 3.0, 'Lu': 3.0,
        'Y': 3.0, 'Sc': 3.0
    }
    
    for elem in elements:
        oxidation_states.append(oxidation_mapping.get(elem, 2.0))
    
    # Load PXRD pattern
    pxrd_file = os.path.join(pxrd_path, f"{sample_id}.xy")
    pxrd_data = np.loadtxt(pxrd_file)
    pxrd_pattern = pxrd_data[:, 1]  # Second column is intensity
    
    # Create atom types
    element_to_idx = {elem: i for i, elem in enumerate(sorted(set(elements)))}
    atom_types = []
    atom_oxidations = []
    
    for elem, count, ox in zip(elements, counts, oxidation_states):
        atom_types.extend([element_to_idx[elem]] * count)
        atom_oxidations.extend([ox] * count)
    
    # Convert to tensors
    batch = {
        'pxrd': torch.FloatTensor(pxrd_pattern).unsqueeze(0),
        'atom_types': torch.LongTensor(atom_types).unsqueeze(0),
        'atom_counts': torch.LongTensor([len(atom_types)]).unsqueeze(0),
        'oxidation_states': torch.FloatTensor(atom_oxidations).unsqueeze(0),
        'padding_mask': torch.zeros(1, len(atom_types), dtype=torch.bool)
    }
    
    # Move to device
    batch = {k: v.to(device) for k, v in batch.items()}
    
    # Predict
    with torch.no_grad():
        predictions = model(batch)
    
    # Extract predictions
    lattice_params = predictions['lattice_params'][0].cpu().numpy()
    positions = predictions['positions'][0, :len(atom_types)].cpu().numpy()
    
    # Determine space group (simplified - always P1 for now)
    space_group = 'P1'
    
    return {
        'sample_id': sample_id,
        'space_group': space_group,
        'lattice_params': lattice_params.tolist(),
        'elements': elements,
        'counts': counts,
        'positions': positions.tolist()
    }


def format_cif(prediction: Dict) -> str:
    """Format prediction as CIF string"""
    # Extract data
    a, b, c, alpha, beta, gamma = prediction['lattice_params']
    
    # Create CIF
    cif_lines = [
        f"data_{prediction['sample_id']}",
        "_cell_length_a    {:.4f}".format(a),
        "_cell_length_b    {:.4f}".format(b),
        "_cell_length_c    {:.4f}".format(c),
        "_cell_angle_alpha {:.2f}".format(alpha),
        "_cell_angle_beta  {:.2f}".format(beta),
        "_cell_angle_gamma {:.2f}".format(gamma),
        "_symmetry_space_group_name_H-M    'P 1'",
        "_symmetry_Int_Tables_number       1",
        "",
        "loop_",
        "_atom_site_label",
        "_atom_site_type_symbol",
        "_atom_site_fract_x",
        "_atom_site_fract_y", 
        "_atom_site_fract_z"
    ]
    
    # Add atoms
    atom_idx = 0
    for elem, count in zip(prediction['elements'], prediction['counts']):
        for i in range(count):
            x, y, z = prediction['positions'][atom_idx]
            # Ensure coordinates are in [0, 1]
            x = x % 1.0
            y = y % 1.0
            z = z % 1.0
            label = f"{elem}{i+1}" if count > 1 else elem
            cif_lines.append(f"{label} {elem} {x:.4f} {y:.4f} {z:.4f}")
            atom_idx += 1
    
    return '\n'.join(cif_lines)


def main():
    parser = argparse.ArgumentParser(description='Crystal structure prediction using CrysformerV2')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--composition', type=str, required=True,
                       help='Path to composition.json file')
    parser.add_argument('--pxrd-dir', type=str, required=True,
                       help='Directory containing PXRD .xy files')
    parser.add_argument('--output', type=str, default='predictions.csv',
                       help='Output CSV file')
    parser.add_argument('--sample-ids', type=str, nargs='+',
                       help='Specific sample IDs to predict (default: all)')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use (cuda/cpu)')
    
    args = parser.parse_args()
    
    # Setup device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Model configuration
    config = {
        'pxrd_dim': 5000,
        'atom_features': 128,
        'hidden_dim': 512,
        'num_layers': 12,
        'num_heads': 8,
        'dropout': 0.1,
        'num_atom_types': 100,
        'max_atoms': 200
    }
    
    # Load model
    print(f"Loading model from {args.checkpoint}...")
    model = load_model(args.checkpoint, config)
    model = model.to(device)
    
    # Get sample IDs
    if args.sample_ids:
        sample_ids = args.sample_ids
    else:
        # Get all samples from composition file
        with open(args.composition, 'r') as f:
            comp_data = json.load(f)
        sample_ids = list(comp_data.keys())
    
    print(f"Predicting {len(sample_ids)} samples...")
    
    # Predict structures
    results = []
    for i, sample_id in enumerate(sample_ids):
        try:
            prediction = predict_structure(
                model, args.composition, args.pxrd_dir, sample_id, device
            )
            
            # Format as CIF
            cif_str = format_cif(prediction)
            
            results.append({
                'ID': sample_id,
                'cif': cif_str
            })
            
            if (i + 1) % 100 == 0:
                print(f"  Processed {i+1}/{len(sample_ids)} samples...")
                
        except Exception as e:
            print(f"Error processing {sample_id}: {e}")
            continue
    
    # Save results
    df = pd.DataFrame(results)
    df.to_csv(args.output, index=False)
    print(f"Saved predictions to {args.output}")


if __name__ == "__main__":
    main()