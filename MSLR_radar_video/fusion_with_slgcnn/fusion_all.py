# -*- coding: utf-8 -*-
"""
Created on Thu Jul  3 02:53:05 2025

@author: sb3682
"""

import pandas as pd
import numpy as np
import os
from pathlib import Path

# Define weights
w_slg = 0.75      # for 2-model fusions
w_md  = 0.25
w_vid = 0.25

# 1) Locate this script on disk
SCRIPT_PATH = Path(__file__).resolve()
SCRIPT_DIR  = SCRIPT_PATH.parent

# 2) Climb upward until we find the project root
project_root = SCRIPT_DIR
while project_root.name != "ICCV_MSLR_2025":
    if project_root.parent == project_root:
        raise RuntimeError("Couldn't find 'ICCV_MSLR_2025' directory")
    project_root = project_root.parent

# Define output directory
output_dir = project_root / "MSLR_radar_video" / "fusion_with_slgcnn" / "predictions"
os.makedirs(output_dir, exist_ok=True)

# Process both test and validation splits
for split in ['test', 'val']:
    # Load logits
    md_path     = project_root / "MSLR_radar_video" / "results" / f"logit_md_{split}.xlsx"
    video_path  = project_root / "MSLR_radar_video" / "results" / f"logit_video_{split}.xlsx"
    slgcnn_path = project_root / "Fusion" / f"logit_slgcnn_{split}.csv"
    
    md_df     = pd.read_excel(md_path)
    video_df  = pd.read_excel(video_path)
    slgcnn_df = pd.read_csv(slgcnn_path)
    
    # Extract IDs and logit matrices
    ids           = md_df['id']
    logits_md     = md_df.drop(columns=['id']).values
    logits_video  = video_df.drop(columns=['id']).values
    logits_slg    = slgcnn_df.drop(columns=['id']).values
    
    # 1) MD + SLGCNN (MD=0.25, SLGCNN=0.75)
    logits_md_slg = w_md * logits_md + w_slg * logits_slg
    pred_md_slg   = np.argmax(logits_md_slg, axis=1)
    pd.DataFrame({'id': ids, 'pred': pred_md_slg}) \
      .to_csv(os.path.join(output_dir, f'fusion_md_slgcnn_{split}.csv'), index=False)
    
    # 2) Video + SLGCNN (Video=0.25, SLGCNN=0.75)
    logits_vid_slg = w_vid * logits_video + w_slg * logits_slg
    pred_vid_slg   = np.argmax(logits_vid_slg, axis=1)
    pd.DataFrame({'id': ids, 'pred': pred_vid_slg}) \
      .to_csv(os.path.join(output_dir, f'fusion_video_slgcnn_{split}.csv'), index=False)
    
    # 3) SLGCNN + MD + Video (SLGCNN=0.5, MD=0.25, Video=0.25)
    logits_all = 0.5 * logits_slg + w_md * logits_md + w_vid * logits_video
    pred_all   = np.argmax(logits_all, axis=1)
    pd.DataFrame({'id': ids, 'pred': pred_all}) \
      .to_csv(os.path.join(output_dir, f'fusion_slgcnn_md_video_{split}.csv'), index=False)
    
    print(f'Fusion CSV files generated for {split}:')
    print(f' - {output_dir}/fusion_md_slgcnn_{split}.csv')
    print(f' - {output_dir}/fusion_video_slgcnn_{split}.csv')
    print(f' - {output_dir}/fusion_slgcnn_md_video_{split}.csv')
