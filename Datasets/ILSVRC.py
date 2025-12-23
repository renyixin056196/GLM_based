import os
from glob import glob
import PIL
import torch
from torchvision.datasets import ImageFolder
from bs4 import BeautifulSoup

#遍历图像文件
class ImageNetDataset_val(ImageFolder):
    def __init__(self, root_dir, transforms=None):
        #root_dir:数据集根目录
        self.img_dir = os.path.join(root_dir, "Data", "CLS-LOC", "val")  #图像数据集的目录路径
        self.annotation_dir = os.path.join(root_dir, "Annotations", "CLS-LOC", "val")  #注释文件的目录路径
        self.classes = os.listdir(self.img_dir)  #图像类别目录列表
        self.transforms = transforms  #图像变换操作
        self.img_data = []  #存储图像文件路径
        self.img_labels = []  #存储图像对应的标签

        #遍历图像文件
        for idx, cls in enumerate(self.classes):  #索引、名称
            # self.class_name.append(cls)
            img_cls_dir = os.path.join(self.img_dir, cls)

            for img in glob(os.path.join(img_cls_dir, '*.JPEG')):  #查找目录中所有.jpeg文件
                #print(img)
                self.img_data.append(img)
                self.img_labels.append(idx)


    #获取图像及其注释
    def __getitem__(self, idx):
        img_path, label = self.img_data[idx], self.img_labels[idx]
        img = PIL.Image.open(img_path).convert('RGB')  #打开图像并转换为RGB格式
        # img.show()
        width, height = img.size
        img_name = os.path.basename(img_path).split('.')[0]  #提取文件名
        # 使用 os.path.join() 构建 anno_path
        anno_path = os.path.join(self.annotation_dir, img_name + ".xml")  #注释文件的路径
        with open(anno_path, 'r') as f:
            file = f.read()
        soup = BeautifulSoup(file, 'html.parser')  #解析注释文件
        if self.transforms:
            img = self.transforms(img)
        objects = soup.findAll('object')  #查找注释文件中的所有object标签

        bnd_box = torch.tensor([])  #初始化边检框张量

        #处理边界框信息
        for object in objects:
            #提取边界框坐标，将边界框坐标转换为224x224尺寸，将边界框坐标添加到bnd_box张量中
            xmin = int(object.bndbox.xmin.text)
            ymin = int(object.bndbox.ymin.text)
            xmax = int(object.bndbox.xmax.text)
            ymax = int(object.bndbox.ymax.text)
            xmin = int(xmin/width*224)
            ymin = int(ymin/height*224)
            xmax = int(xmax/width*224)
            ymax = int(ymax/height*224)
            if bnd_box.dim()==1:
                bnd_box = torch.tensor((xmin, ymin, xmax, ymax)).unsqueeze(0)
            else:
                bnd_box = torch.cat((bnd_box, torch.tensor((xmin, ymin, xmax, ymax)).unsqueeze(0)), dim=0)
        # print(bnd_box.shape)
        #返回数据样本
        sample = {'image': img, 'label': label, 'filename': img_name, 'num_objects': len(objects), 'bnd_box': bnd_box, 'img_path': img_path}
        return sample

    def __len__(self):
        return len(self.img_data)