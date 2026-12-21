from torch.utils.data import Dataset
import os
import lmdb
import torchvision
import pickle
import numpy as np
import cv2
# from ...utils import draw_kpts

totensor = torchvision.transforms.ToTensor()


def to_homogeneous(M):
    return np.vstack([M, [0, 0, 1]],dtype=np.float32)

def random_affine(
    rot_range=(-15, 15),     # degrees
    scale_range=(0.95, 1.05),  # uniform scale
    shear_range=(-0.01, 0.01), # x-shear
    trans_range=(-10, 10)    # pixels
):
    # Random parameters
    r = np.deg2rad(np.random.uniform(*rot_range))
    s = np.random.uniform(*scale_range)
    h = np.random.uniform(*shear_range)
    tx = np.random.uniform(*trans_range)
    ty = np.random.uniform(*trans_range)

    # Rotation
    R = np.array([
        [np.cos(r), -np.sin(r)],
        [np.sin(r),  np.cos(r)]
    ])

    # Scaling (uniform)
    S = np.array([
        [s, 0],
        [0, s]
    ])

    # X-shear
    H = np.array([
        [1, h],
        [0, 1]
    ])

    # Linear part
    A = R @ H @ S

    # Assemble affine matrix
    M = np.array([
        [A[0, 0], A[0, 1], tx],
        [A[1, 0], A[1, 1], ty],
        [      0,       0,  1]
    ], dtype=np.float32)

    return M

class GFSTDataset(Dataset):
    def __init__(self, lmdb_path, crop_size=(768, 768)):
        super().__init__()
        self.crop_size = crop_size
        assert(os.path.exists(lmdb_path))
        self.lmdb_path = lmdb_path
        # self.env = lmdb.open(lmdb_path,readonly=True,max_readers=1,lock=False,readahead=False,meminit=False)
        # Important: do not create LMDB Environment here for Windows workers.
        self.env = None

        # Read database length only once.
        env = self._open_lmdb()
        with env.begin(write=False) as txn:
            self.length = txn.stat()["entries"]
        env.close()

    def _open_lmdb(self):
        return lmdb.open(
            self.lmdb_path,
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False,
            max_readers=128,
            subdir=os.path.isdir(self.lmdb_path),
        )

    def _get_env(self):
        # Each DataLoader worker independently opens its own environment.
        if self.env is None:
            self.env = self._open_lmdb()
        return self.env
    
    def __len__(self):
        return self.length
    
    def __getitem__(self, index):
        env = self._get_env()
        key = f"{index:08d}".encode("ascii")
        with env.begin() as txn:
            # key = f"{index:08d}".encode("ascii")
            value = txn.get(key)
            sample = pickle.loads(value)

        img_sar, img_opt = sample['sar'], sample['opt']
        h, w = img_sar.shape[:2]
        max_trans = img_sar.shape[0] - self.crop_size[0]
        trans = (-max_trans/2, max_trans/2)
        M1, M2 = random_affine(trans_range=trans), random_affine(trans_range=trans)
        warped1, warped2 = cv2.warpPerspective(img_sar, M1, (h, w)), \
                           cv2.warpPerspective(img_opt, M2, (h, w))
        M1_2 = M2 @ np.linalg.inv(M1) # (x1,y1) is matched with M1_2*(x1,y1,1)
        return {'sar': totensor(warped1), 'opt': totensor(warped2), 'M12': M1_2}
        # return {'sar': totensor(img_sar), 'opt': totensor(img_opt)}

        
