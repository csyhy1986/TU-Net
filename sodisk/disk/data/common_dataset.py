from torch.utils.data import Dataset
from torch.utils.data import DataLoader
import os
import numpy as np
import torch
from PIL import Image

# totensor = torchvision.transforms.ToTensor()
# hflip = torchvision.transforms.RandomHorizontalFlip()
# def transform_augment(img_list, min_max=(0, 1)):    
#     imgs = [totensor(img) for img in img_list]
#     # if split == 'train':
#     #     imgs = torch.stack(imgs, 0)
#     #     imgs = hflip(imgs)
#     #     imgs = torch.unbind(imgs, dim=0)
#     ret_img = [img * (min_max[1] - min_max[0]) + min_max[0] for img in imgs]
#     return ret_img
class CLS_ST12(Dataset):
    def __init__(self, dir:str, type = 'urban'):
        img_path = dir + "\\{}".format(type)
        assert(os.path.exists(img_path))
        
        sar_img_path = os.path.join(img_path,'s1')
        opt_img_path = os.path.join(img_path,'s2')

        sar_img_files = os.listdir(sar_img_path)
        self.pair_paths = []
        for sar_f in sar_img_files:
            suffix = os.path.splitext(sar_f)
            if suffix[1] == '.png':
                flag = str.split(suffix[0],'_')
                if flag[2] == "s1":
                    sar_name, opt_name = sar_f , sar_f[::-1].replace("1s",'2s',1)[::-1]
                    sar_path, opt_path = os.path.join(sar_img_path,sar_name), os.path.join(opt_img_path,opt_name)
                    if os.path.exists(sar_path) and os.path.exists(opt_path):
                        self.pair_paths.append((sar_path, opt_path))
    
    def __len__(self):
        return len( self.pair_paths)
    
    def __getitem__(self, index):
        sar_path, opt_path = self.pair_paths[index][0], self.pair_paths[index][1]
        img_sar = np.ascontiguousarray(Image.open(sar_path).convert('RGB'))
        img_opt = np.ascontiguousarray(Image.open(opt_path).convert('RGB'))
        ts_sar = torch.from_numpy(img_sar).to(torch.float32)/255
        ts_opt = torch.from_numpy(img_opt).to(torch.float32)/255
        
        return (ts_sar.permute(2,0,1), ts_opt.permute(2,0,1), 
                torch.tensor([0,0],dtype=torch.int32),
                torch.tensor([0,0],dtype=torch.int32))


class OSdataset(Dataset):
    def __init__(self, dir:str, size = 512, mode = "test"):
        img_path = dir + "\\{}\\".format(size) + mode
        assert(os.path.exists(img_path))

        img_files = os.listdir(img_path)
        self.pair_paths = []
        for file_nm in img_files:
            suffix = os.path.splitext(file_nm)
            if suffix[1] == '.png' and  suffix[0][:3] == 'opt':
                sar_name, opt_name = file_nm.replace("opt","sar"), file_nm
                self.pair_paths.append((os.path.join(img_path,sar_name), os.path.join(img_path,opt_name)))
    
    def __len__(self):
        return len( self.pair_paths)
    
    def __getitem__(self, index):
        sar_path, opt_path = self.pair_paths[index][0], self.pair_paths[index][1]
        img_sar = np.ascontiguousarray(Image.open(sar_path).convert('RGB'))
        img_opt = np.ascontiguousarray(Image.open(opt_path).convert('RGB'))
        ts_sar = torch.from_numpy(img_sar).to(torch.float32)/255
        ts_opt = torch.from_numpy(img_opt).to(torch.float32)/255
        
        return (ts_sar.permute(2,0,1), ts_opt.permute(2,0,1), 
                torch.tensor([0,0],dtype=torch.int32),
                torch.tensor([0,0],dtype=torch.int32))
    
# Example usage
if __name__ == "__main__":
    # input_folder = "./"
    # output_lmdb_path = "lmdb"
    # images_to_lmdb(input_folder, output_lmdb_path)

    ds = OSdataset('data\\test\\OSdataset')
    test_loader = DataLoader(ds,batch_size=4, num_workers=0)
    for i, data in enumerate(test_loader):
        sar_img, opt_img = data[0]*255, data[1]*255
        if (i%100==0):
            print(i)
        Image.fromarray(sar_img[0].permute(2, 1, 0).numpy().astype(np.uint8)).convert('RGB').save('sar.png',"png")
        Image.fromarray(opt_img[0].permute(2, 1, 0).numpy().astype(np.uint8)).convert('RGB').save('opt.png',"png")
