import torch, math
import numpy as np

from disk import MatchedPairs, NpArray
from disk.geom import distance_matrix
import torch

def classify_pairs(kps1, kps2, th):
    '''
    classifies keypoint pairs as either possible or impossible under
    epipolar constraints
    '''

    distances_cls = torch.norm((kps1 - kps2), dim=1) < th

    # the distance is asymmetric, so we check if both 2_to_1 is
    # correct and 1_to_2.
    return distances_cls

import torch

def greedy_threshold_matching(D, threshold):
    """
    GPU-only, non-batched, greedy thresholded one-to-one matching
    """
    device = D.device
    r, c = D.shape

    # Step 1: threshold
    valid = D <= threshold
    if not valid.any():
        return (
            torch.empty((0,), dtype=torch.long, device=device),
            torch.empty((0,), dtype=torch.long, device=device),
        )

    # Step 2: candidates
    rows, cols = torch.nonzero(valid, as_tuple=True)
    dists = D[rows, cols]

    # Step 3: sort by distance
    order = torch.argsort(dists)
    rows = rows[order]
    cols = cols[order]

    # Step 4: greedy selection using masks
    used_rows = torch.zeros(r, dtype=torch.bool, device=device)
    used_cols = torch.zeros(c, dtype=torch.bool, device=device)

    keep = torch.zeros(rows.shape[0], dtype=torch.bool, device=device)

    # This loop is ON GPU (tensor ops), no Python-side branching on data
    for i in range(rows.shape[0]):
        ri = rows[i]
        ci = cols[i]
        if not used_rows[ri] and not used_cols[ci]:
            keep[i] = True
            used_rows[ri] = True
            used_cols[ci] = True

    rows = rows[keep]
    cols = cols[keep]

    return rows, cols




class DiscreteMetric(torch.nn.Module):
    def __init__(self, th=2., lm_kp=0., lm_tp=1., lm_fp=-0.25):
        super(DiscreteMetric, self).__init__() 

        self.th   = th
        self.lm_kp = lm_kp
        self.lm_tp = lm_tp
        self.lm_fp = lm_fp

    def forward(
        self,
        matches: NpArray[MatchedPairs], # [N_scenes, N_per_scene choose 2]
        M1_2
    ):
        N_scenes = len(matches)

        stats = np.zeros(N_scenes, dtype=object)

        for i_scene in range(N_scenes):
            m12 = M1_2[i_scene]
            stats[i_scene] = self._loss_one_pair(matches[i_scene], m12)

        return stats
    
    def apply_homography(self, xs, H, eps=1e-8):
        """
        xs: (N, 2)
        H : (3, 3)
        return: (N, 2)
        """
        N = xs.shape[0]

        # 1. Convert to homogeneous coordinates
        ones = torch.ones((N, 1), device=xs.device, dtype=xs.dtype)
        xs_h = torch.cat([xs, ones], dim=1)   # (N, 3)

        # 2. Apply homography
        ys_h = (H @ xs_h.T).T                 # (N, 3)

        # 3. De-homogenize
        ys = ys_h[:, :2] / (ys_h[:, 2:3] + eps)

        return ys

    def _loss_one_pair(self, pairs: MatchedPairs, m12):
        detected_kps1, detected_kps2 = pairs.kps1, pairs.kps2

        homo_kps2 = self.apply_homography(detected_kps1[pairs.matches[0]],m12)
        kps2 = detected_kps2[pairs.matches[1]]
        good_matches = classify_pairs(homo_kps2, kps2, th=self.th)
        decs_matched_idx1, desc_matched_idx2 = pairs.matches[0][good_matches], pairs.matches[1][good_matches]

        homo_kps2 = self.apply_homography(pairs.kps1,m12)
        kps2 = pairs.kps2
        dist_kps = torch.cdist(homo_kps2,kps2)
        posn_matched_idx1, posn_matched_idx2 = greedy_threshold_matching(dist_kps,self.th)

        stats = {
            'kps': (pairs.kps1, pairs.kps2),
            'dmatches': (decs_matched_idx1, desc_matched_idx2),
            'pmatches': (posn_matched_idx1, posn_matched_idx2)
        }

        return stats
