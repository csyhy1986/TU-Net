import torch
    
class HomographyReward:
    def __init__(self, th=2., lm_tp=1., lm_fp=-0.25):
        self.th   = th
        self.lm_tp = lm_tp
        self.lm_fp = lm_fp

    def __call__(
        self,
        kps1,
        kps2,
        m12
    ):
        '''
        assigns all pairs of keypoints across (kps1, kps2) a reward depending
        if the are correct or incorrect under homography constraints
        '''
        good = self.classify(kps1, kps2, m12)
        return self.lm_tp * good + self.lm_fp * (~good), good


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



    def classify(
        self,
        kps1,
        kps2,
        m12
    ):
        '''
        classifies all pairs of keypoints across (kps1, kps2) as correct or
        incorrect depending on distances
        '''
        kps1 = self.apply_homography(kps1,m12)
        distances = torch.cdist(kps1,kps2)
        distances_cls = distances < self.th 

        # idx = torch.nonzero(distances_cls)

        return distances_cls
