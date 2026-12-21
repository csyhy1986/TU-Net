import torch, argparse
from torch.utils.data import DataLoader
from disk.data.gfst_dataset import GFSTDataset
from disk.model import DISK
import os
from utils import draw_matches_cv2
import cv2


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


def find_cycle_consistent_matches(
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


def main(cfg):
    DEV   = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    dataset_name = cfg.dataset_name
    res_dir = ".\\test\\detect\\" + dataset_name
    if not os.path.exists(res_dir):
        os.makedirs(res_dir)

    dataset_path = "..\\Training_data\\" + dataset_name + "\\test_data.lmdb"
    dataset = GFSTDataset(dataset_path, crop_size=(cfg.height, cfg.width))
    ds_loader = DataLoader(dataset,batch_size=1, shuffle = False)
    
    state_dict = torch.load(cfg.model_path, map_location='cpu')
    if 'extractor' in state_dict:
        weights = state_dict['extractor']
    elif 'disk' in state_dict:
        weights = state_dict['disk']
    else:
        raise KeyError('Incompatible weight file!')
    disk = DISK(window=8)
    disk.load_state_dict(weights)
    disk = disk.to(DEV).eval()

    with torch.no_grad():
        repetitive_rates = []
        for i, batch_data in enumerate(ds_loader):
            sar_imgs, opt_imgs = batch_data['sar'].to(DEV), batch_data['opt'].to(DEV)
            M1_2 = batch_data['M12'].to(DEV)
            sar_feats, opt_feats = disk.features(sar_imgs, opt_imgs, kind='nms')

            N_scenes = len(sar_feats)
            for i_scene in range(N_scenes):
                features1, features2 = sar_feats[i_scene], opt_feats[i_scene]
                p1, p2 = features1.kp,features2.kp
                desc1, desc2 = features1.desc,features2.desc
                t_match = find_cycle_consistent_matches(p1, p2,M1_2[i_scene],return_distances=False)
                img_rst = draw_matches_cv2(sar_imgs[i_scene],opt_imgs[i_scene],p1, p2, t_match, 2)
                repetitive_rates.append(1.0*t_match.shape[0]/desc1.shape[0])

                img_nm, feat_nm = res_dir + "\\" + f"{i}_{i_scene}.png", res_dir + "\\" + f"{i}_{i_scene}.pt"
                cv2.imwrite(img_nm,img_rst)
                torch.save({"desc1": desc1, "desc2": desc2, "match_idx": t_match},feat_nm)

        rpttr_nm = res_dir + "\\" + f"{dataset_name}.dat"
        with open(rpttr_nm,"w") as fp:
            for r in repetitive_rates:
                fp.write(f"{r}\n")
    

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
        help=('Whether to extract features using the non-maxima suppresion mode or '
              'through training-time grid sampling technique')
    )
    parser.add_argument(
         '--model_path', type=str, default='./artifacts/save-84.pth',
        help="Path to the model's .pth save file"
    )
    parser.add_argument('--detection-scores', action='store_true')
    
    parser.add_argument(
        '--h5_path',
        default= './test/detect',
        help=("Directory where keypoints.h5 and descriptors.h5 will be stored. This"
              " will be created if it doesn't already exist.")
    )
    parser.add_argument(
        '--image_path',
        default= "..\\Training_data\\isprs_sar_opt_data\\test_data.lmdb",
        help="Directory with images to be processed."
    )
    parser.add_argument(
        '--dataset_name',
        default= "isprs_sar_opt_data",
        help="Directory with images to be processed."
    )
    cfg = parser.parse_args()

    main(cfg)
