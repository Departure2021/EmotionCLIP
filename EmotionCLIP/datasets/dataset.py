import torch
import os
import numpy as np
from PIL import Image
import torch.nn.functional as F
from torch.utils.data import Dataset

class EEG_Dataset(Dataset):
    """
    自定义数据集: 将所有受试者每次实验的 npy 文件拆分为 1692 个小的 npy 文件.
    每个样本名称(npy 文件)名称格式为: subject_subjectId_section_sectionId_id_label.npy
    Args:
        images_path: Path of the EEG signal file.
        image_height (int): Height of spatial map in the EEG signal
        image_width (int): Width of spatial map in the EEG signal.
        transform:
    """

    def __init__(self, images_path: list, image_height: int, image_width: int, num_classes=3, feature='DE_PSD', map_type='SST', transform=None):
        self.images_path = images_path
        self.image_height = image_height
        self.image_width = image_width
        self.feature = feature
        self.map_type = map_type
        self.transform = transform
        self.num_classes = num_classes
        if map_type == 'SST':
            self.data_1D_to_2D = self._data_1D_to_2D_

    def __len__(self):
        return len(self.images_path)

    def _data_1D_to_2D_(self, data_1D, X=9, Y=9, size=None):
        """ Z-Score 标准化: 去均值，去标准差 (放在resize之后进行，效果不好)"""
        data_1D = (data_1D - np.mean(data_1D)) / np.std(data_1D)

        data_2D = np.zeros([X, Y])
        data_2D[0, 3:6] = data_1D[0:3]
        data_2D[1, 3], data_2D[1, 5] = data_1D[3], data_1D[4]
        for i in range(5):
            data_2D[i + 2, :] = data_1D[5 + i * 9:5 + (i + 1) * 9]
        data_2D[7, 1:8] = data_1D[50:57]
        data_2D[8, 2:7] = data_1D[57:62]

        if not size:
            size = (self.image_height, self.image_width)

        # 256 LANCZOS > BICUBIC         128 BICUBIC > LANCZOS
        data = np.array(Image.fromarray(data_2D).resize(size, resample=Image.BICUBIC)) # BICUBIC 96.25% DE only-spatial LANCZOS
        #data = (data - np.mean(data)) / np.std(data) # (放在resize之后进行，效果不好)
        return data

    def _data_1D_to_2D_4DaNN(self, data_1D, X=19, Y=19, size=None):
        """ 去均值，去标准差 """
        #data_1D = (data_1D - np.mean(data_1D)) / np.std(data_1D)

        data_2D = np.zeros([X, Y])

        data_2D[0, 7], data_2D[0, 9], data_2D[0, 11] = data_1D[0], data_1D[1], data_1D[2]
        data_2D[2, 5], data_2D[2, 13] = data_1D[3], data_1D[4]
        for i in range(5):
            for j in range(9):
                data_2D[2 * i + 4, 1 + 2 * j] = data_1D[5 + i * 9 + j]

        for i in range(7):
            data_2D[14, 3 + 2 * i] = data_1D[50 + i]

        #for i in range(5):
        #    data_2D[16, 5 + 2 * i] = data_1D[57 + i]

        data_2D[16, 5], data_2D[16, 13] = data_1D[57], data_1D[61]
        data_2D[18, 7], data_2D[18, 9], data_2D[18, 11] = data_1D[58], data_1D[59], data_1D[60]

        if not size:
            size = (self.image_height, self.image_width)

        data = np.array(Image.fromarray(data_2D).resize(size, resample=Image.BICUBIC))
        data = (data - np.mean(data)) / np.std(data)
        return data


    def __getitem__(self, item):
        """ data = [image_frames, image_channels, num_channels] """
        data = np.load(self.images_path[item])
        t, c, d = data.shape[0], data.shape[1], data.shape[2]

        label = os.path.splitext(self.images_path[item])[0].split('_')[-1]
        label = torch.as_tensor(int(label))
        labels = F.one_hot(label, num_classes=self.num_classes)

        data = data.reshape([-1, d])
        if self.map_type == 'SST':
            img = np.array([self._data_1D_to_2D_(x) for x in data])
        else:
            img = np.array([self._data_1D_to_2D_4DaNN(x) for x in data])
        img = img.reshape(t, c, self.image_height, self.image_width)
        if self.feature == 'DE':
            img = img[:, 0::2, :, :]
        elif self.feature == 'PSD':
            img = img[:, 1::2, :, :]
        elif self.feature == "Conv_Fusion":
            img = img
        else:
            indices = [0, 2, 4, 6, 8, 10, 1, 3, 5, 7, 9, 11]
            #indices = [0, 2, 4, 6, 8, 1, 3, 5, 7, 9]
            #indices = [2, 4, 6, 8, 10, 3, 5, 7, 9, 11]
            img = img[:, indices, :]

        return img, labels

    @staticmethod
    def collate_fn(batch):
        images, labels = tuple(zip(*batch))
        # images = {tuple:batch}
        # images[0] = ndarray:[image_frames, image_channels, image_height, image_width]

        # 如果 list 中有 ndarrays，则选择 list->ndarrays->tensor 转换速度更快
        images = np.array(images)
        images = torch.as_tensor(images)

        labels = np.array(labels)
        labels = torch.as_tensor(labels)
        return images, labels