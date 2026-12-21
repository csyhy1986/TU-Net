import torch, argparse
from torch.utils.data import DataLoader
from disk.data import get_datasets
from disk.model import DISK
import os
import cv2
import numpy as np

import torch

from tqdm import tqdm


def pairwise_descriptor_distance(
    desc1: torch.Tensor,
    desc2: torch.Tensor,
    metric: str = "l2",
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Compute pairwise descriptor distances.

    Args:
        desc1: (N1, D)
        desc2: (N2, D)
        metric: "l2" or "cosine"
        eps: numerical stability for cosine

    Returns:
        dists: (N1, N2)
    """
    if desc1.ndim != 2 or desc2.ndim != 2:
        raise ValueError("desc1 and desc2 must be 2D tensors")
    if desc1.shape[1] != desc2.shape[1]:
        raise ValueError("desc1 and desc2 must have the same descriptor dimension")

    if metric == "l2":
        dists = torch.cdist(desc1, desc2, p=2)

    elif metric == "cosine":
        desc1_n = desc1 / (desc1.norm(dim=1, keepdim=True) + eps)
        desc2_n = desc2 / (desc2.norm(dim=1, keepdim=True) + eps)
        sim = desc1_n @ desc2_n.t()   # cosine similarity
        dists = 1.0 - sim             # smaller is better

    else:
        raise ValueError(f"Unsupported metric: {metric}")

    return dists


def find_cycle_consistent_matches_by_descriptors(
    desc1: torch.Tensor,
    desc2: torch.Tensor,
    metric: str = "l2",
    mutual_check: bool = True,
    max_distance: float = None,
    ratio_thresh: float = None,
    return_distances: bool = True,
):
    """
    Match points using descriptor nearest neighbors + cycle consistency.

    Cycle consistency here means mutual nearest-neighbor:
        j = NN(desc1[i] in desc2)
        i = NN(desc2[j] in desc1)

    Args:
        desc1: (N1, D) descriptors for p1
        desc2: (N2, D) descriptors for p2
        metric: "l2" or "cosine"
        mutual_check: whether to enforce forward-backward consistency
        max_distance: optional descriptor distance threshold
        ratio_thresh: optional Lowe ratio threshold, e.g. 0.8
        return_distances: whether to return matched descriptor distances

    Returns:
        matches: (K, 2) LongTensor, each row is [idx_in_p1, idx_in_p2]

        If return_distances:
            match_dists: (K,) descriptor distance for each accepted match
    """

    device = desc1.device
    dtype = desc1.dtype
    desc2 = desc2.to(device=device, dtype=dtype)

    d12 = pairwise_descriptor_distance(desc1, desc2, metric=metric)  # (N1, N2)

    # Forward NN: desc1 -> desc2
    nn12_dist, nn12_idx = d12.min(dim=1)  # (N1,), (N1,)

    keep = torch.ones_like(nn12_dist, dtype=torch.bool, device=device)

    # Optional mutual nearest-neighbor cycle consistency
    if mutual_check:
        nn21_dist, nn21_idx = d12.min(dim=0)  # (N2,), (N2,)
        i_idx = torch.arange(desc1.shape[0], device=device)
        keep = keep & (nn21_idx[nn12_idx] == i_idx)

    # Optional absolute distance threshold
    if max_distance is not None:
        keep = keep & (nn12_dist <= max_distance)

    # Optional Lowe ratio test
    if ratio_thresh is not None:
        if desc2.shape[0] < 2:
            raise ValueError("Need at least 2 descriptors in desc2 to use ratio test")
        top2_vals, _ = torch.topk(d12, k=2, dim=1, largest=False)
        ratio = top2_vals[:, 0] / (top2_vals[:, 1] + 1e-12)
        keep = keep & (ratio <= ratio_thresh)

    matched_i = torch.arange(desc1.shape[0], device=device)[keep]
    matched_j = nn12_idx[keep]
    matches = torch.stack([matched_i, matched_j], dim=1)

    if return_distances:
        match_dists = nn12_dist[keep]
        return matches, match_dists

    return matches


def apply_homography_torch(points: torch.Tensor, H: torch.Tensor, eps: float = 1e-8):
    """
    Apply homography H to 2D points.

    Args:
        points: (N, 2) tensor
        H: (3, 3) tensor
        eps: small constant to avoid divide-by-zero

    Returns:
        warped_points: (N, 2) tensor
    """
    ones = torch.ones((points.shape[0], 1), dtype=points.dtype, device=points.device)
    points_h = torch.cat([points, ones], dim=1)          # (N, 3)

    warped_h = (H @ points_h.T).T                        # (N, 3)
    denom = warped_h[:, 2:3].clamp(min=eps)
    warped = warped_h[:, :2] / denom
    return warped


def pairwise_distances(x: torch.Tensor, y: torch.Tensor):
    """
    Compute pairwise Euclidean distances between x and y.

    Args:
        x: (N, 2)
        y: (M, 2)

    Returns:
        dists: (N, M)
    """
    return torch.cdist(x, y, p=2)


def find_cycle_consistent_matches_by_geometry(
    p1: torch.Tensor,
    p2: torch.Tensor,
    M1_2: torch.Tensor,
    forward_thresh: float = 3.0,
    backward_thresh: float = 3.0,
    return_distances: bool = True,
):
    """
    Find partial matches between point sets p1 and p2 using homography cycle consistency.

    A match (i, j) is accepted if:
      1. j is the nearest neighbor in p2 of H * p1[i]
      2. i is the nearest neighbor in p1 of H^{-1} * p2[j]
      3. nearest-neighbor relation is mutual
      4. forward reprojection error <= forward_thresh
      5. backward reprojection error <= backward_thresh

    Args:
        p1: (N1, 2) tensor
        p2: (N2, 2) tensor
        M1_2: (3, 3) homography from p1 to p2
        forward_thresh: max || H p1[i] - p2[j] ||
        backward_thresh: max || H^{-1} p2[j] - p1[i] ||
        return_distances: whether to also return errors

    Returns:
        matches: (K, 2) LongTensor, each row is [idx_in_p1, idx_in_p2]

        If return_distances:
            forward_errors: (K,)
            backward_errors: (K,)
    """


    device = p1.device
    dtype = p1.dtype

    p2 = p2.to(device=device, dtype=dtype)
    M1_2 = M1_2.to(device=device, dtype=dtype)

    # Inverse homography
    M2_1 = torch.linalg.inv(M1_2)

    # Warp points forward and backward
    p1_to_p2 = apply_homography_torch(p1, M1_2)   # (N1, 2)
    p2_to_p1 = apply_homography_torch(p2, M2_1)   # (N2, 2)

    # Forward NN: warped p1 -> p2
    d12 = pairwise_distances(p1_to_p2, p2)        # (N1, N2)
    nn12_dist, nn12_idx = d12.min(dim=1)          # for each p1[i], best p2[j]

    # Backward NN: warped p2 -> p1
    d21 = pairwise_distances(p2_to_p1, p1)        # (N2, N1)
    nn21_dist, nn21_idx = d21.min(dim=1)          # for each p2[j], best p1[i]

    # Mutual nearest-neighbor under cycle constraint
    i_idx = torch.arange(p1.shape[0], device=device)
    j_idx = nn12_idx
    mutual = (nn21_idx[j_idx] == i_idx)

    # Threshold forward/backward reprojection error
    ok_forward = nn12_dist <= forward_thresh
    ok_backward = nn21_dist[j_idx] <= backward_thresh

    keep = mutual & ok_forward & ok_backward

    matched_i = i_idx[keep]
    matched_j = j_idx[keep]
    matches = torch.stack([matched_i, matched_j], dim=1)

    if return_distances:
        forward_errors = nn12_dist[keep]
        backward_errors = nn21_dist[matched_j]
        return matches, forward_errors, backward_errors

    return matches

import torch


def intersect_matches(m1: torch.Tensor, m2: torch.Tensor) -> torch.Tensor:
    """
    Find joint matches that appear in both m1 and m2.

    Args:
        m1: (K1, 2) tensor
        m2: (K2, 2) tensor

    Returns:
        joint: (K, 2) tensor of matches present in both
    """
    if m1.ndim != 2 or m1.shape[1] != 2:
        raise ValueError("m1 must have shape (K1, 2)")
    if m2.ndim != 2 or m2.shape[1] != 2:
        raise ValueError("m2 must have shape (K2, 2)")

    device = m1.device
    m2 = m2.to(device=device)

    # Compare every row in m1 against every row in m2
    eq = (m1[:, None, :] == m2[None, :, :])   # (K1, K2, 2)
    row_match = eq.all(dim=2)                 # (K1, K2)

    keep = row_match.any(dim=1)               # (K1,)
    joint = m1[keep]

    return joint

import torch

def intersect_and_difference_matches(m1: torch.Tensor, m2: torch.Tensor):
    """
    Split m2 into:
      - joint matches: rows present in both m1 and m2
      - error matches: rows present in m2 but not m1

    Args:
        m1: (K1, 2) tensor, homography matches, ground truth
        m2: (K2, 2) tensor, descriptor matches, prediction

    Returns:
        joint: (Kj, 2)
        error_matches: (Kh, 2)
    """
    if m1.ndim != 2 or m1.shape[1] != 2:
        raise ValueError("m1 must have shape (K1, 2)")
    if m2.ndim != 2 or m2.shape[1] != 2:
        raise ValueError("m2 must have shape (K2, 2)")

    m1i = m1.long()
    m2i = m2.long().to(m1.device)

    if m1i.numel() == 0:
        return m1i, m1i[:0]

    if m2i.numel() == 0:
        return m1i[:0], m2i

    # Compute a unique key per match
    max_j = torch.max(torch.cat([m1i[:, 1], m2i[:, 1]])) + 1
    key1 = m1i[:, 0] * max_j + m1i[:, 1]
    key2 = m2i[:, 0] * max_j + m2i[:, 1]

    # Find which m2 rows are in m1 (joint)
    is_joint_in_m2 = torch.isin(key2, key1)

    joint = m2i[is_joint_in_m2]       # rows in both
    error = m2i[~is_joint_in_m2]      # rows in m2 but not in m1
    return joint, error

def pad_to_same_height(img1: np.ndarray, img2: np.ndarray):
    h1 = img1.shape[0]
    h2 = img2.shape[0]
    H = max(h1, h2)

    def _pad(img, H):
        if img.shape[0] == H:
            return np.ascontiguousarray(img)
        pad_bottom = H - img.shape[0]
        out = cv2.copyMakeBorder(
            img, 0, pad_bottom, 0, 0,
            borderType=cv2.BORDER_CONSTANT,
            value=(0, 0, 0)
        )
        return np.ascontiguousarray(out)

    return _pad(img1, H), _pad(img2, H)


def _draw_match_set(vis, p1_np, p2_np, matches_np, x_offset,
                    point_radius, point_color, line_color, line_thickness):
    for i1, i2 in matches_np:
        x1, y1 = p1_np[i1]
        x2, y2 = p2_np[i2]

        pt1 = (int(round(float(x1))), int(round(float(y1))))
        pt2 = (int(round(float(x2 + x_offset))), int(round(float(y2))))

        cv2.circle(vis, pt1, point_radius, point_color, -1, lineType=cv2.LINE_AA)
        cv2.circle(vis, pt2, point_radius, point_color, -1, lineType=cv2.LINE_AA)
        cv2.line(vis, pt1, pt2, line_color, line_thickness, lineType=cv2.LINE_AA)
        
def tensor2img(img_tensor: torch.Tensor, min_max = (0,255)):
    dev = img_tensor.device.type
    if dev == 'cuda':
        img_tensor = img_tensor.cpu().detach().clone()
    else:
        img_tensor = img_tensor.detach().clone()
    img = img_tensor * (min_max[1] - min_max[0]) + min_max[0]
    return img.numpy().astype(np.uint8).transpose((1,2,0))

def ensure_3ch(img: np.ndarray) -> np.ndarray:
    """
    Make image 3-channel BGR.
    """
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.ndim == 3 and img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    raise ValueError(f"Unsupported OpenCV image shape: {img.shape}")

def draw_matches(
    img1: torch.Tensor,
    img2: torch.Tensor,
    p1: torch.Tensor,
    p2: torch.Tensor,
    m1: torch.Tensor, #ground truth
    m2: torch.Tensor, #predication
    point_radius: int = 4,
    line_thickness: int = 1,
    draw_all_points: bool = False,
    all_point_radius: int = 2,
):
    """
    Draw:
      - joint matches (m1 ∩ m2) in green
      - error matches matches (m2 \\ m1) in red

    Args:
        img1, img2: torch image tensors
        p1, p2: (N, 2) tensors of xy points
        m1: homography matches, (K1, 2)
        m2: descriptor matches, (K2, 2)

    Returns:
        vis: OpenCV BGR image
        joint: joint matches tensor
        error_m: error matches tensor
    """
    if p1.ndim != 2 or p1.shape[1] != 2:
        raise ValueError("p1 must have shape (N1, 2)")
    if p2.ndim != 2 or p2.shape[1] != 2:
        raise ValueError("p2 must have shape (N2, 2)")

    joint, error = intersect_and_difference_matches(m1, m2)

    img1, img2 = tensor2img(img1), tensor2img(img2)
    # img1_cv = ensure_3ch(img1)
    # img2_cv = ensure_3ch(img2)

    # img1_cv = ensure_3ch(torch_img_to_cv2(img1))
    # img2_cv = ensure_3ch(torch_img_to_cv2(img2))
    # img1_cv, img2_cv = pad_to_same_height(img1_cv, img2_cv)

    w1 = img1.shape[1]
    vis = np.hstack([img1, img2])
    vis = np.ascontiguousarray(vis)

    p1_np = p1.detach().cpu().numpy()
    p2_np = p2.detach().cpu().numpy()
    joint_np = joint.detach().cpu().numpy()
    error_only_np = error.detach().cpu().numpy()

    if draw_all_points:
        for x, y in p1_np:
            cv2.circle(
                vis,
                (int(round(float(x))), int(round(float(y)))),
                all_point_radius,
                (0, 0, 255),   # red
                -1,
                lineType=cv2.LINE_AA,
            )
        for x, y in p2_np:
            cv2.circle(
                vis,
                (int(round(float(x + w1))), int(round(float(y)))),
                all_point_radius,
                (0, 0, 255),   # red
                -1,
                lineType=cv2.LINE_AA,
            )

    # Draw homography-only first so joint matches stay visually on top
    _draw_match_set(
        vis=vis,
        p1_np=p1_np,
        p2_np=p2_np,
        matches_np=error_only_np,
        x_offset=w1,
        point_radius=point_radius,
        point_color=(0, 0, 255),   # red
        line_color=(0, 0, 255),    # red
        line_thickness=line_thickness,
    )

    _draw_match_set(
        vis=vis,
        p1_np=p1_np,
        p2_np=p2_np,
        matches_np=joint_np,
        x_offset=w1,
        point_radius=point_radius,
        point_color=(0, 255, 0),     # green
        line_color=(0, 255, 0),      # green
        line_thickness=line_thickness,
    )

    return vis, joint, error_only_np



def main(cfg):
    DEV   = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    dataset_name = cfg.dataset_name
    res_dir = "./test/" + dataset_name + "/" + cfg.model_name
    if not os.path.exists(res_dir):
        os.makedirs(res_dir)

    dataset_path = "H:\\SAR-Optical-data\\data\\raw_data\\data\\" + dataset_name
    #dataset = GFSTDataset(dataset_path, crop_size=(cfg.height, cfg.width))
    ds_loader  = get_datasets(dataset_path,idx=1,crop_size=(cfg.height, cfg.width))#DataLoader(dataset,batch_size=1, shuffle = False)
    
    model_path = cfg.model_path#"artifacts/"+cfg.model_path+".pth"
    state_dict = torch.load(model_path, map_location='cpu')
    if 'extractor' in state_dict:
        weights = state_dict['extractor']
    elif 'disk' in state_dict:
        weights = state_dict['disk']
    else:
        raise KeyError('Incompatible weight file!')
    disk = DISK(window=8,cfg=cfg)
    disk.load_state_dict(weights)
    disk = disk.to(DEV).eval()

    with torch.no_grad():
        results = []
        for i, batch_data in tqdm(enumerate(ds_loader)):
            sar_imgs, opt_imgs = batch_data['sar'].to(DEV), batch_data['opt'].to(DEV)
            M1_2 = batch_data['M12'].to(DEV)
            sar_feats, opt_feats = disk.features(sar_imgs, opt_imgs, kind='nms')

            N_scenes = len(sar_feats)
            for i_scene in range(N_scenes):
                features1, features2 = sar_feats[i_scene], opt_feats[i_scene]
                p1, p2 = features1.kp, features2.kp
                desc1, desc2 = features1.desc, features2.desc
                m12 = M1_2[i_scene]
                pos_match = find_cycle_consistent_matches_by_geometry(p1, p2,m12,return_distances=False)
                desc_match = find_cycle_consistent_matches_by_descriptors(desc1,desc2,return_distances=False)
                img_rst, joint_matches, homo_only = draw_matches(sar_imgs[i_scene],opt_imgs[i_scene], 
                                                                  p1, p2, pos_match, desc_match,1)
                
                results.append((joint_matches.shape[0]/pos_match.shape[0], 
                                joint_matches.shape[0]/desc_match.shape[0],
                                joint_matches.shape[0]))

                img_nm, feat_nm = res_dir + "/" + f"{i}_{i_scene}.png", res_dir + "/" + f"{i}_{i_scene}.pt"
                cv2.imwrite(img_nm,img_rst)
                # save_dict = {
                #     "desc1": desc1, "desc2": desc2, 
                #     "pts1": p1, "pts2": p2,
                #     "img_shape_1": sar_imgs[i_scene].shape[1:],
                #     "img_shape_2": opt_imgs[i_scene].shape[1:],
                #     "gt_match_idx": pos_match,
                #     "desc_match_idx": desc_match}
                # torch.save(save_dict,feat_nm)

        rpttr_nm = res_dir + "/" + f"{dataset_name}.dat"
        with open(rpttr_nm,"w") as fp:
            for r in results:
                fp.write(f"recall:{r[0]}, precision:{r[1]}, ncm:{r[2]}\n")
    

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=(
        "Script for detection and description (but not matching) of keypoints. "
        "It processes all images with extension given by `--image-extension` found "
        "in `image-path` directory. Images are resized to `--height` x `--width` "
        "for internal processing (padding them if necessary) and the output "
        "coordinates are then transformed back to original image size."),
    
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        '--height', default=224, type=int,
        help='rescaled height (px). If unspecified, image is not resized in height dimension'
    )
    parser.add_argument(
        '--width', default=224, type=int,
        help='rescaled width (px). If unspecified, image is not resized in width dimension'
    )
    parser.add_argument(
        '--f16', action='store_true',
        help='Store descriptors in fp16 (half precision) format'
    )
    parser.add_argument('--window', type=int, default=5, help='NMS window size')
    parser.add_argument(
        '--n', type=int, default=None,
        help='Maximum number of features to extract. If unspecified, the number is not limited'
    )
    parser.add_argument(
        '--mode', choices=['nms', 'rng'], default='nms',
        help=('Whether to extract features using the non-maxima suppresion mode or'
              'through training-time grid sampling technique')
    )
    parser.add_argument(
            '--model_name', type=str, default='twin_unet_v1', choices=["pure_unet", 
                                                                         "twin_unet_v1", 
                                                                         ],
            help="Path to the model's .pth save file"
        )
    parser.add_argument(
            '--model_path', type=str, default='artifacts/QXSLAB_SAROPT_OSdataset/save-99-finetune.pth',
            help="Path to the model's .pth save file"
        )
    parser.add_argument('--detection-scores', action='store_true')
    
    parser.add_argument(
        '--dataset_name', type=str, default= 'QXSLAB_SAROPT_OSdataset', choices=["isprs_sar_opt_data", "QXSLAB_SAROPT_OSdataset"],
        help=('Path to the datasets.'),
    )
    cfg = parser.parse_args()

    main(cfg)
