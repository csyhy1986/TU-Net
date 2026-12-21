import torch
import numpy as np
import torch
import cv2


def torch_img_to_cv2(img: torch.Tensor) -> np.ndarray:
    """
    Convert a torch image tensor to an OpenCV image.

    Supported input shapes:
        (H, W)
        (1, H, W)
        (3, H, W)
        (H, W, 1)
        (H, W, 3)

    Returns:
        np.ndarray:
            grayscale: (H, W), uint8
            color:     (H, W, 3), uint8, BGR
    """
    if not isinstance(img, torch.Tensor):
        raise TypeError("img must be a torch.Tensor")

    x = img.detach().cpu()

    if x.ndim == 2:
        arr = x.numpy()
    elif x.ndim == 3:
        if x.shape[0] in (1, 3):  # CHW -> HWC
            arr = x.permute(1, 2, 0).numpy()
        elif x.shape[2] in (1, 3):  # already HWC
            arr = x.numpy()
        else:
            raise ValueError(f"Unsupported image shape: {tuple(x.shape)}")
    else:
        raise ValueError(f"Unsupported image shape: {tuple(x.shape)}")

    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]

    # convert dtype/range to uint8
    if np.issubdtype(arr.dtype, np.floating):
        if arr.max() <= 1.0:
            arr = arr * 255.0
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    # RGB -> BGR for OpenCV
    if arr.ndim == 3 and arr.shape[2] == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

    return arr


def ensure_3ch(img: np.ndarray) -> np.ndarray:
    """
    Make image 3-channel BGR.
    """
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.ndim == 3 and img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    raise ValueError(f"Unsupported OpenCV image shape: {img.shape}")


def pad_to_same_height(img1: np.ndarray, img2: np.ndarray):
    """
    Bottom-pad two images to the same height.
    """
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    H = max(h1, h2)

    def pad(img, target_h):
        h, w = img.shape[:2]
        if h == target_h:
            return img
        pad_bottom = target_h - h
        return cv2.copyMakeBorder(
            img, 0, pad_bottom, 0, 0,
            borderType=cv2.BORDER_CONSTANT,
            value=(0, 0, 0)
        )

    return pad(img1, H), pad(img2, H)


def draw_matches_cv2(
    img1: torch.Tensor,
    img2: torch.Tensor,
    p1: torch.Tensor,
    p2: torch.Tensor,
    matches: torch.Tensor,
    point_radius: int = 4,
    point_color=(0, 255, 255),   # yellow in BGR
    line_color=(0, 255, 0),      # green in BGR
    line_thickness: int = 1,
    draw_all_points: bool = True,
    all_point_color=(0, 0, 255), # red in BGR
    all_point_radius: int = 2,
):
    """
    Draw matched points using OpenCV.

    Args:
        img1, img2: torch image tensors
        p1: (N1, 2) tensor, xy coordinates in img1
        p2: (N2, 2) tensor, xy coordinates in img2
        matches: (K, 2) LongTensor, [idx_in_p1, idx_in_p2]

    Returns:
        vis: horizontally stacked OpenCV BGR image
    """
    if p1.ndim != 2 or p1.shape[1] != 2:
        raise ValueError("p1 must have shape (N1, 2)")
    if p2.ndim != 2 or p2.shape[1] != 2:
        raise ValueError("p2 must have shape (N2, 2)")
    if matches.ndim != 2 or matches.shape[1] != 2:
        raise ValueError("matches must have shape (K, 2)")
    
    img1, img2 = tensor2img(img1), tensor2img(img2)

    img1_cv = ensure_3ch(img1)
    img2_cv = ensure_3ch(img2)
    img1_cv, img2_cv = pad_to_same_height(img1_cv, img2_cv)

    h1, w1 = img1_cv.shape[:2]
    h2, w2 = img2_cv.shape[:2]

    vis = np.hstack([img1_cv, img2_cv])

    p1_np = p1.detach().cpu().numpy()
    p2_np = p2.detach().cpu().numpy()
    matches_np = matches.detach().cpu().numpy()

    vis = np.ascontiguousarray(vis)
    if draw_all_points:
        for x, y in p1_np:
            cv2.circle(
                vis,
                center=(int(round(x)), int(round(y))),
                radius=all_point_radius,
                color=all_point_color,
                thickness=-1,
                lineType=cv2.LINE_AA,
            )
        for x, y in p2_np:
            cv2.circle(
                vis,
                center=(int(round(x + w1)), int(round(y))),
                radius=all_point_radius,
                color=all_point_color,
                thickness=-1,
                lineType=cv2.LINE_AA,
            )

    for i1, i2 in matches_np:
        x1, y1 = p1_np[i1]
        x2, y2 = p2_np[i2]

        pt1 = (int(round(x1)), int(round(y1)))
        pt2 = (int(round(x2 + w1)), int(round(y2)))

        cv2.circle(
            vis,
            center=pt1,
            radius=point_radius,
            color=point_color,
            thickness=-1,
            lineType=cv2.LINE_AA,
        )
        cv2.circle(
            vis,
            center=pt2,
            radius=point_radius,
            color=point_color,
            thickness=-1,
            lineType=cv2.LINE_AA,
        )
        cv2.line(
            vis,
            pt1=pt1,
            pt2=pt2,
            color=line_color,
            thickness=line_thickness,
            lineType=cv2.LINE_AA,
        )

    return vis

def tensor2img(img_tensor: torch.Tensor, min_max = (0,255)):
    dev = img_tensor.device.type
    if dev == 'cuda':
        img_tensor = img_tensor.cpu().detach().clone()
    else:
        img_tensor = img_tensor.detach().clone()
    img = img_tensor * (min_max[1] - min_max[0]) + min_max[0]
    return img.numpy().astype(np.uint8).transpose((1,2,0))

def tensor2imgs(img_tensor: torch.Tensor, min_max = (0,255)):
    dev = img_tensor.device.type
    if dev == 'cuda':
        img_tensor = img_tensor.cpu().numpy().copy()
    else:
        img_tensor = img_tensor.cpu().numpy().copy()
    batch =img_tensor.shape[0]
    imgs = []
    for b in range(batch):
        imgs.append(img_tensor[b])
    ret_imgs = [img * (min_max[1] - min_max[0]) + min_max[0] for img in imgs]
    imgs = [img.transpose(1,2,0).astype(np.uint8) for img in ret_imgs]
    return imgs

# def save_tensor_imgs(img_tensor: torch.Tensor, dir="debug", min_max = (0,255), name = "img"):
#     imgs = tensor2imgs(img_tensor,min_max)
#     for i, img in enumerate(imgs):
#         img = Image.fromarray(img)
#         img.save(f"{dir}\\{name}_{i}.png")



def draw_kpts(img:np.array, kpts):
    img = np.ascontiguousarray(img)
    for x, y in kpts:
        cv2.circle(
            img,
            center=(int(x), int(y)),
            radius=3,
            color=(0, 255, 255),
            thickness=-1
        )
    return img

def draw_linesegments(img:np.array,pts1, pts2): 
    img = np.ascontiguousarray(img)
    for (x1, y1), (x2, y2) in zip(pts1, pts2):
        cv2.line(
            img,
            (int(x1), int(y1)),
            (int(x2), int(y2)),
            (0, 255, 0),
            2
        )
    return img



def match_marks(sar_img, opt_img, kps1: torch.Tensor, kps2: torch.Tensor, matches):
    (dmatches, pmatches) = matches
    repeat_kps1, repeat_kps2 = kps1[pmatches[0],:], kps2[pmatches[1],:]
    matched_kps1, matched_kps2 = kps1[dmatches[0],:], kps2[dmatches[1],:]

    kp_img1, kp_img2 = draw_kpts(sar_img, repeat_kps1), draw_kpts(opt_img, repeat_kps2)#draw key points
    cat_img = np.concatenate((kp_img1,kp_img2),axis=1)
    if matched_kps1.size(dim=0) == 0:
        return cat_img

    dx = kp_img2.shape[1]
    matched_kps2 = matched_kps2 + torch.tensor(np.array([dx,0])).to(kps2.device)
    img = draw_linesegments(cat_img,matched_kps1,matched_kps2)
    return img

def draw_matches(sar_imgs, opt_imgs, match_stats, file_name = "match_SAR_OPT", dir = "debug"):
    # (detected_kps1,detected_kps2) = match_stats['kps']
    # (decs_matched_idx1, desc_matched_idx2) = match_stats['dmatches']
    # (posn_matched_idx1, posn_matched_idx2) = match_stats['pmatches']
    assert sar_imgs.shape == opt_imgs.shape
    assert sar_imgs.shape[0] == match_stats.shape[0]
    assert sar_imgs.dim() == 4
    sar_imgs, opt_imgs = tensor2imgs(sar_imgs), tensor2imgs(opt_imgs)
    assert len(sar_imgs) == len(opt_imgs)
    B = len(sar_imgs)
    for i in range(B):
        matches = (match_stats[i]['dmatches'], match_stats[i]['pmatches'])
        (kps1, kps2) = match_stats[i]['kps']
        img = match_marks(sar_imgs[i],opt_imgs[i],kps1,kps2,matches)
        cv2.imwrite(f"{dir}//{file_name}_{i}.png", img)


def draw_matches(sar_imgs, opt_imgs, match_stats, file_name = "match_SAR_OPT", dir = "debug"):
    # (detected_kps1,detected_kps2) = match_stats['kps']
    # (decs_matched_idx1, desc_matched_idx2) = match_stats['dmatches']
    # (posn_matched_idx1, posn_matched_idx2) = match_stats['pmatches']
    assert sar_imgs.shape == opt_imgs.shape
    assert sar_imgs.shape[0] == match_stats.shape[0]
    assert sar_imgs.dim() == 4
    sar_imgs, opt_imgs = tensor2imgs(sar_imgs), tensor2imgs(opt_imgs)
    assert len(sar_imgs) == len(opt_imgs)
    B = len(sar_imgs)
    for i in range(B):
        matches = (match_stats[i]['dmatches'], match_stats[i]['pmatches'])
        (kps1, kps2) = match_stats[i]['kps']
        img = match_marks(sar_imgs[i],opt_imgs[i],kps1,kps2,matches)
        cv2.imwrite(f"{dir}//{file_name}_{i}.png", img)





# def draw_match_marks_on_img(img1, img2, kp1, kp2):
#     cat_img = np.concatenate((img1,img2),axis=1)
#     img = Image.fromarray(cat_img)
#     img = ImageDraw.Draw(img)
#     img = match_marks(img,img1.shape[1],kp1,kp2)
#     return img._image


# def draw_labeled_matches(img_tensor1, img_tensor2, kp1, kp2, labels):
#     if labels.sum() != 0:
#         img1, img2 = tensor2img(img_tensor1), tensor2img(img_tensor2)
#         indices = torch.nonzero(labels)
#         id1, id2 = indices[:,0], indices[:,1]
#         matched_kp1, matched_kp2 = kp1[id1,:], kp2[id2,:]
#         img = draw_match_marks_on_img(img1,img2,matched_kp1,matched_kp2)
#         return img



# def draw_match_labels(sar_imgs: torch.Tensor, opt_imgs: torch.Tensor, 
#                       feats1, feats2, 
#                       stats,
#                       dir = "debug",
#                       name = "match_labels"):
#     assert len(feats1) == len(feats2)
#     assert sar_imgs.shape == opt_imgs.shape
#     assert len(feats1) == opt_imgs.shape[0]
#     B = len(feats1)
#     for i in range(B):
#         feat1, feat2 = feats1[i], feats2[i]
#         kp1, kp2 = feat1.kp, feat2.kp
#         img1, img2 = sar_imgs[i], opt_imgs[i]
#         label = stats[i]['label']

#         assert kp1.shape[0] == label.shape[0]
#         assert kp2.shape[0] == label.shape[1]

#         if label.sum() != 0:
#             img = draw_labeled_matches(img1,img2,kp1,kp2,label)
#             img.save(f"{dir}\\{name}_{i}.png")





        


        
        
        


