import pandas as pd
import numpy as np
from scipy.special import softmax
import os

def process_split(split: str):
    print(f"🔄 Loading logits files for split: {split}...")

    # load the three sources for this split
    slgcn_df = pd.read_csv(f'Fusion/logit_slgcnn_{split}.csv')
    md_df    = pd.read_excel(f'MSLR_radar_video/results/logit_md_{split}.xlsx')
    video_df = pd.read_excel(f'MSLR_radar_video/results/logit_video_{split}.xlsx')

    # sort & align
    slgcn_df = slgcn_df.sort_values('id').reset_index(drop=True)
    md_df    = md_df.sort_values('id').reset_index(drop=True)
    video_df = video_df.sort_values('id').reset_index(drop=True)

    assert np.array_equal(slgcn_df['id'], md_df['id']),   "❌ ID mismatch: SLGCN vs MD"
    assert np.array_equal(slgcn_df['id'], video_df['id']), "❌ ID mismatch: SLGCN vs Video"
    print("✅ IDs aligned across all sources.")

    # extract logits
    slgcn_logits = slgcn_df.iloc[:, 1:].values
    md_logits    = md_df.iloc[:, 1:].values
    video_logits = video_df.iloc[:, 1:].values

    # fuse & predict
    fused_logits = 0.5 * slgcn_logits + 0.25 * md_logits + 0.25 * video_logits
    fused_probs  = softmax(fused_logits, axis=1)
    preds        = np.argmax(fused_probs, axis=1)

    # build result DF
    result_df = pd.DataFrame({
        'id':  slgcn_df['id'],
        'pred': preds
    })

    # ensure output dir
    output_dir = 'Final_prediction'
    os.makedirs(output_dir, exist_ok=True)

    # save with split suffix
    output_path = os.path.join(output_dir, f'Final_LIS_prediction_{split}.csv')
    result_df.to_csv(output_path, index=False)
    print(f"🎉 Saved prediction for '{split}' → {output_path}\n")

def main():
    for split in ['val', 'test']:
        process_split(split)

if __name__ == "__main__":
    main()
