import torch
import torchvision.transforms as transforms
import os
import numpy as np
import gc
import argparse
import random
import datetime
from tqdm import tqdm
from torch.utils.data import DataLoader, Subset, Dataset
from utils.bounding_box import getBoudingBox_multi
import matplotlib.pyplot as plt
import torch.nn as nn
from PIL import Image
import sys
import Methods.Glm.ViT as ViT_GLM
from Methods.Glm.GLM import GLM
import timm

# ================= 修复 timm 版本兼容性 =================
try:
    import timm.layers

    sys.modules['timm.models.layers.patch_embed'] = timm.layers
    sys.modules['timm.models.layers'] = timm.layers
except ImportError:
    pass


# ================= ABPC 计算函数 =================
def calculate_abpc(model, image, mask, target_label, device, steps=10):
    prev_grad_state = torch.is_grad_enabled()
    torch.set_grad_enabled(True)

    try:
        image.requires_grad_(True)
        c, h, w = image.squeeze(0).shape
        total_pixels = h * w
        scope = np.linspace(0, 1, steps + 1)

        mask_flat = mask.view(-1).detach()
        _, morf_indices = torch.sort(mask_flat, descending=True)
        _, lerf_indices = torch.sort(mask_flat, descending=False)

        lerf_probs = []
        morf_probs = []

        model.zero_grad()
        orig_output = model(image)
        orig_prob = torch.softmax(orig_output, dim=1)[0, target_label].item()

        for ratio in scope:
            k = int(total_pixels * ratio)
            if k == 0:
                lerf_probs.append(orig_prob)
                morf_probs.append(orig_prob)
                continue

            # MoRF (Removing most relevant -> Score should drop)
            img_morf = image.clone()
            img_morf_flat = img_morf.view(1, 3, -1)
            indices_to_remove = morf_indices[:k]
            img_morf_flat[:, :, indices_to_remove] = 0
            img_morf = img_morf_flat.view(1, 3, h, w)

            model.zero_grad()
            out_morf = model(img_morf)
            prob_morf = torch.softmax(out_morf, dim=1)[0, target_label].item()
            morf_probs.append(prob_morf)

            # LeRF (Removing least relevant -> Score should stay high)
            img_lerf = image.clone()
            img_lerf_flat = img_lerf.view(1, 3, -1)
            indices_to_remove = lerf_indices[:k]
            img_lerf_flat[:, :, indices_to_remove] = 0
            img_lerf = img_lerf_flat.view(1, 3, h, w)

            model.zero_grad()
            out_lerf = model(img_lerf)
            prob_lerf = torch.softmax(out_lerf, dim=1)[0, target_label].item()
            lerf_probs.append(prob_lerf)

        auc_lerf = np.mean(lerf_probs)
        auc_morf = np.mean(morf_probs)

        # ABPC = LeRF - MoRF (Higher is better)
        return (auc_lerf - auc_morf), auc_lerf, auc_morf

    finally:
        torch.set_grad_enabled(prev_grad_state)
        image.requires_grad_(False)
        model.zero_grad()


# ================= 自定义 Dataset =================
class CUB200(Dataset):
    def __init__(self, root, image_size=224, train=True, transform=None):
        self.root = root
        self.image_size = image_size
        self.transform = transform
        self.train = train
        self.images_file = os.path.join(root, 'images.txt')
        self.image_class_labels_file = os.path.join(root, 'image_class_labels.txt')
        self.bounding_boxes_file = os.path.join(root, 'bounding_boxes.txt')
        self.train_test_split_file = os.path.join(root, 'train_test_split.txt')

        self.img_id_to_path = {}
        with open(self.images_file, 'r') as f:
            for line in f:
                img_id, path = line.split()
                self.img_id_to_path[img_id] = path

        self.img_id_to_label = {}
        with open(self.image_class_labels_file, 'r') as f:
            for line in f:
                img_id, label = line.split()
                self.img_id_to_label[img_id] = int(label) - 1

        self.img_id_to_bbox = {}
        with open(self.bounding_boxes_file, 'r') as f:
            for line in f:
                parts = line.split()
                img_id = parts[0]
                x, y, w, h = map(float, parts[1:])
                self.img_id_to_bbox[img_id] = [x, y, w, h]

        self.ids = []
        with open(self.train_test_split_file, 'r') as f:
            for line in f:
                img_id, is_train = line.split()
                if (train and is_train == '1') or (not train and is_train == '0'):
                    self.ids.append(img_id)

    def __getitem__(self, index):
        img_id = self.ids[index]
        path = os.path.join(self.root, 'images', self.img_id_to_path[img_id])
        img = Image.open(path).convert('RGB')

        w_orig, h_orig = img.size
        img = img.resize((self.image_size, self.image_size), Image.BILINEAR)
        w_scale = self.image_size / float(w_orig)
        h_scale = self.image_size / float(h_orig)

        bbox = self.img_id_to_bbox[img_id]
        x, y, w, h = bbox
        x1 = x * w_scale
        y1 = y * h_scale
        x2 = (x + w) * w_scale
        y2 = (y + h) * h_scale

        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(self.image_size, x2), min(self.image_size, y2)
        bbox_tensor = torch.tensor([x1, y1, x2, y2])

        if self.transform is not None:
            img = self.transform(img)
        label = self.img_id_to_label[img_id]
        return img, label, bbox_tensor

    def __len__(self):
        return len(self.ids)


def set_seed(seed):
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


if __name__ == "__main__":
    # ================= 参数与设置 =================
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str, default='./CUB_200_2011')
    parser.add_argument('--threshold', type=float, default=0.5)
    args = parser.parse_args()

    # 显存清理
    torch.cuda.empty_cache()
    gc.collect()

    MODEL = 'vit_base_patch16_224'
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    set_seed(777)

    IMG_SIZE = 224
    class_num = 200
    THRESHOLD = args.threshold

    # 结果保存路径
    result_dir = './result'
    # 修改保存文件夹名称，因为不再是“Perfect Cases”对比，而是 GLM 的结果
    vis_dir = os.path.join('heatmaps', 'GLM_Results')
    os.makedirs(result_dir, exist_ok=True)
    os.makedirs(vis_dir, exist_ok=True)

    # 结果文件初始化
    current_time = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    result_file_path = os.path.join(result_dir, f"{current_time}_GLM_results.txt")

    # ================= 数据加载 =================
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])

    print("Loading dataset...")
    validset = CUB200(root=args.data_root, transform=transform, train=False)

    # 获取权重路径
    current_dir_pth = os.path.dirname(os.path.abspath(__file__))
    weight_path = os.path.join(current_dir_pth, 'finetuned_vit_cub200.pth')
    print(f"Loading weights from: {weight_path}")
    checkpoint = torch.load(weight_path, map_location=device, weights_only=False)
    state_dict = checkpoint.state_dict() if hasattr(checkpoint, 'state_dict') else checkpoint

    # 创建 DataLoader (Batch Size = 1)
    all_indices = list(range(len(validset)))
    fixed_subset = Subset(validset, all_indices)
    validloader = DataLoader(dataset=fixed_subset, batch_size=1, shuffle=False)

    # ================= 初始化 GLM =================
    print("Initializing GLM method...")

    # 加载模型
    model_glm = ViT_GLM.create_model(MODEL, pretrained=False, num_classes=class_num).to(device)
    model_glm.load_state_dict(state_dict, strict=True)
    model_glm.eval()

    # 加载方法
    glm_method = GLM(model_glm, attention_matrix_layer='attn_drop', attention_grad_layer='attn_drop')

    # ================= 统计累加器 =================
    accumulator = {
        'iou': 0.0, 'pixel_acc': 0.0, 'dice': 0.0, 'precision': 0.0, 'recall': 0.0,
        'abpc': 0.0, 'lerf': 0.0, 'morf': 0.0,
        'count_bbox': 0, 'count_abpc': 0
    }

    print("Starting Main Loop (GLM Only)...")

    MAX_IMG_COUNT = 500  # 最大处理的【有效】图片数
    img_processed = 0

    pbar = tqdm(total=MAX_IMG_COUNT, desc="Valid Images Processed")

    for i, (image_raw, label, bnd_box) in enumerate(validloader):
        if img_processed >= MAX_IMG_COUNT:
            break

        image_raw = image_raw.to(device)
        label_t = torch.tensor([int(label)]).to(device)
        bnd_box = bnd_box.to(device).squeeze(0).long()

        # === 0. 预测准确性检查 ===
        with torch.no_grad():
            output = model_glm(image_raw)
            pred = output.argmax(dim=1)

        if pred != label_t:
            continue  # 预测错误，跳过

        # === 1. GLM 生成解释 ===
        img_in = image_raw.clone()
        # GLM 不需要 requires_grad=True，因为是在内部反向传播，或者根据具体实现，
        # 这里的 GLM 类似乎是基于梯度的，但在 generate 内部处理。
        # 此处保持原始逻辑中的调用方式：
        _, mask = glm_method.generate(img_in)

        # === 2. Mask 处理 ===
        mask_reshaped = mask.reshape(1, 1, 14, 14)
        upsample = torch.nn.Upsample(224, mode='bilinear', align_corners=False)
        mask_upsampled = upsample(mask_reshaped)
        mask_norm = (mask_upsampled - mask_upsampled.min()) / (mask_upsampled.max() - mask_upsampled.min())

        # === 3. 计算 定位指标 (Loc Metrics) ===
        mask_bnd_box = getBoudingBox_multi(mask_norm, threshold=THRESHOLD).to(device)

        if mask_bnd_box.dim() == 2 and mask_bnd_box.shape[0] > 1:
            areas = (mask_bnd_box[:, 2] - mask_bnd_box[:, 0]) * (mask_bnd_box[:, 3] - mask_bnd_box[:, 1])
            max_idx = torch.argmax(areas)
            mask_bnd_box = mask_bnd_box[max_idx]

        mask_bnd_box = mask_bnd_box.squeeze().long()

        if mask_bnd_box.dim() == 0 or mask_bnd_box.shape[0] != 4:
            pr_x1, pr_y1, pr_x2, pr_y2 = 0, 0, 0, 0
        else:
            pr_x1, pr_y1, pr_x2, pr_y2 = mask_bnd_box[0].item(), mask_bnd_box[1].item(), mask_bnd_box[2].item(), \
                mask_bnd_box[3].item()

        gt_x1, gt_y1, gt_x2, gt_y2 = bnd_box[0].item(), bnd_box[1].item(), bnd_box[2].item(), bnd_box[3].item()

        inter_x1 = max(gt_x1, pr_x1);
        inter_y1 = max(gt_y1, pr_y1);
        inter_x2 = min(gt_x2, pr_x2);
        inter_y2 = min(gt_y2, pr_y2)
        inter_w = max(0, inter_x2 - inter_x1);
        inter_h = max(0, inter_y2 - inter_y1)
        inter_area = inter_w * inter_h

        gt_area = max(0, gt_x2 - gt_x1) * max(0, gt_y2 - gt_y1)
        pr_area = max(0, pr_x2 - pr_x1) * max(0, pr_y2 - pr_y1)
        union_area = gt_area + pr_area - inter_area
        eps = 1e-6

        iou_val = inter_area / (union_area + eps)
        prec_val = inter_area / (pr_area + eps)
        rec_val = inter_area / (gt_area + eps)
        dice_val = (2 * inter_area) / (gt_area + pr_area + eps)

        # Pixel Acc
        mask_gt = torch.zeros((224, 224), device=device)
        mask_pr = torch.zeros((224, 224), device=device)
        gt_x1, gt_y1 = max(0, gt_x1), max(0, gt_y1);
        gt_x2, gt_y2 = min(224, gt_x2), min(224, gt_y2)
        pr_x1, pr_y1 = max(0, pr_x1), max(0, pr_y1);
        pr_x2, pr_y2 = min(224, pr_x2), min(224, pr_y2)
        if gt_x2 > gt_x1 and gt_y2 > gt_y1: mask_gt[gt_y1:gt_y2, gt_x1:gt_x2] = 1
        if pr_x2 > pr_x1 and pr_y2 > pr_y1: mask_pr[pr_y1:pr_y2, pr_x1:pr_x2] = 1
        tp = torch.sum(mask_gt * mask_pr);
        tn = torch.sum((1 - mask_gt) * (1 - mask_pr))
        pixel_acc_val = ((tp + tn) / (224 * 224)).item()

        # === 4. 计算 ABPC / LeRF / MoRF ===
        val_abpc, val_lerf, val_morf = calculate_abpc(model_glm, img_in, mask_norm, label_t, device, steps=10)

        # === 5. 累加统计 ===
        accumulator['iou'] += iou_val
        accumulator['pixel_acc'] += pixel_acc_val
        accumulator['dice'] += dice_val
        accumulator['precision'] += prec_val
        accumulator['recall'] += rec_val
        accumulator['count_bbox'] += 1

        accumulator['abpc'] += val_abpc
        accumulator['lerf'] += val_lerf
        accumulator['morf'] += val_morf
        accumulator['count_abpc'] += 1

        # === 6. 保存可视化结果 ===
        # 这里默认保存所有有效图片，如果只需保存部分，可增加 if i < 50: 等判断
        mask_np = mask_norm.cpu().detach().numpy().squeeze()
        image_np = image_raw.cpu().detach().numpy().squeeze().transpose(1, 2, 0)
        image_np = (image_np * 0.5) + 0.5

        plt.figure(figsize=(4, 4))
        plt.imshow(image_np)
        plt.imshow(mask_np, cmap='jet', alpha=0.5)
        plt.axis('off')

        save_name = f"GLM_img_{i}.png"
        plt.savefig(os.path.join(vis_dir, save_name), bbox_inches='tight', pad_inches=0)
        plt.close()

        img_processed += 1
        pbar.update(1)

    pbar.close()

    # ================= 结果汇总与输出 =================
    print("\n" + "=" * 30 + " Final GLM Evaluation Report " + "=" * 30)

    with open(result_file_path, 'w') as f:
        f.write(f"Evaluation Report - {current_time}\n")
        f.write(f"Method: GLM (Gradient Local Mean)\n")
        f.write(f"Total Valid Images Processed: {img_processed}\n")
        f.write("=" * 60 + "\n\n")

        acc = accumulator
        n_bbox = acc['count_bbox'] if acc['count_bbox'] > 0 else 1
        n_abpc = acc['count_abpc'] if acc['count_abpc'] > 0 else 1

        res_str = []
        res_str.append(f"Top-1 Loc IoU   : {(acc['iou'] / n_bbox):.4f}")
        res_str.append(f"Pixel Accuracy  : {(acc['pixel_acc'] / n_bbox):.4f}")
        res_str.append(f"Dice Score      : {(acc['dice'] / n_bbox):.4f}")
        res_str.append(f"Precision       : {(acc['precision'] / n_bbox):.4f}")
        res_str.append(f"Recall          : {(acc['recall'] / n_bbox):.4f}")
        res_str.append(f"ABPC Score      : {(acc['abpc'] / n_abpc):.4f}")
        res_str.append(f"LeRF AUC        : {(acc['lerf'] / n_abpc):.4f}")
        res_str.append(f"MoRF AUC        : {(acc['morf'] / n_abpc):.4f}")
        res_str.append("-" * 40)

        for line in res_str:
            print(line)
            f.write(line + "\n")

    print(f"\nResults saved to: {result_file_path}")
    print(f"GLM Heatmaps saved to: {vis_dir}")