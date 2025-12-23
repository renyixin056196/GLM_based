import torch
from torch.utils.data import Dataset
from PIL import Image
import os

class CUB200(Dataset):
    def __init__(self, root, transform=None):
        self.root = root
        self.transform = transform
        self.image_size = 224  # 假设目标图像大小为224x224

        # 加载图像名称和边界框数据
        # 这里假设有两个列表：imgs_name_train 和 imgs_bbox_train
        # 你需要根据实际数据集加载这些数据
        imgs_name_train = self._load_image_names()
        imgs_bbox_train = self._load_image_bboxes()

        self.data = self._get_imgs(imgs_name_train, imgs_bbox_train)

    def _load_image_names(self):
        # 加载图像名称的逻辑
        # 示例：返回图像名称的列表
        return ["image1.jpg", "image2.jpg"]  # 根据实际数据集修改

    def _load_image_bboxes(self):
        # 加载图像边界框的逻辑
        # 示例：返回边界框的列表
        return [(50, 50, 200, 200), (30, 30, 180, 180)]  # 根据实际数据集修改

    def _get_imgs(self, imgs_name, imgs_bbox):
        data = []
        for i, img_name in enumerate(imgs_name):
            img_path = os.path.join(self.root, img_name)
            img = self._convert_and_resize(img_path, imgs_bbox[i])
            if img is not None:
                # 假设存在label变量，实际使用时需要根据具体情况修改
                label = 0  # 根据实际情况设置label
                data.append((img, label, imgs_bbox[i]))
        return data

    def _convert_and_resize(self, img_path, img_bbox):
        try:
            img = Image.open(img_path)
            img_width, img_height = img.size

            # 检查并调整边界框
            left, upper, right, lower = img_bbox
            left = max(0, left)
            upper = max(0, upper)
            right = min(img_width, right)
            lower = min(img_height, lower)

            # 调试输出
            print(f"Image path: {img_path}")
            print(f"Original bbox: {img_bbox}")
            print(f"Adjusted bbox: {(left, upper, right, lower)}")

            # 确保边界框不超出图像边界
            img = img.resize((self.image_size, self.image_size), box=(left, upper, right, lower))
            return img
        except Exception as e:
            print(f"Error processing image {img_path}: {e}")
            return None

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        image, label, bnd_box = self.data[idx]
        if self.transform:
            image = self.transform(image)
        return {'image': image, 'label': label, 'bnd_box': bnd_box}