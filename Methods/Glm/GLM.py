import torch
from einops.layers.torch import Reduce, Rearrange
import numpy as np
from torch.autograd import Variable


class GLM:
    """ Implementation of GLM-based method with Noise Ablation Support."""

    def __init__(self, model, attention_matrix_layer='attn_drop', attention_grad_layer='attn_drop',
                 head_fusion='sum', layer_fusion='sum', smooth_grad_n=10, smooth_grad_sigma=0.1,
                 noise_type='gaussian'):  # [新增] noise_type 参数
        """
        Args:
            noise_type (str): 'gaussian', 'uniform', or 'laplace'
        """
        self.model = model
        self.head = None
        self.width = None
        self.head_fusion = head_fusion
        self.layer_fusion = layer_fusion
        self.smooth_grad_n = smooth_grad_n
        self.smooth_grad_sigma = smooth_grad_sigma
        self.noise_type = noise_type.lower()  # [新增] 保存噪声类型

        self.attn_matrix = []
        self.grad_attn = []

        hook_registered = False
        for name, module in self.model.named_modules():
            if attention_matrix_layer in name:
                module.register_forward_hook(self.get_attn_matrix)
                hook_registered = True
            if attention_grad_layer in name:
                module.register_full_backward_hook(self.get_grad_attn)
                hook_registered = True

        if not hook_registered:
            print(f"Warning: GLM hooks not registered! Check layer names: '{attention_matrix_layer}'")

    def get_attn_matrix(self, module, input, output):
        if not hasattr(self, 'attn_matrix'): self.attn_matrix = []
        self.attn_matrix.append(output[:, :, 0:1, :].detach())
        b, h, n, d = output.shape
        self.head = h
        self.width = int((n - 1) ** 0.5)

    def get_grad_attn(self, module, grad_input, grad_output):
        if not hasattr(self, 'grad_attn'): self.grad_attn = []
        self.grad_attn.append(grad_output[0][:, :, 0:1, :].detach())

    def generate(self, input_tensor, cls_idx=None):
        self.attn_matrix = []
        self.grad_attn = []

        input_batch = input_tensor.repeat(self.smooth_grad_n, 1, 1, 1)
        x = input_batch.data.cpu().numpy()

        # 计算标准差基准
        stdev = self.smooth_grad_sigma * (np.max(x) - np.min(x))

        # [修改] 根据 noise_type 生成不同的噪声
        if self.noise_type == 'gaussian':
            # 高斯分布: N(0, stdev)
            noise = np.random.normal(0, stdev, x.shape).astype(np.float32)

        elif self.noise_type == 'uniform':
            # 均匀分布: U[-limit, limit]
            # 为了公平对比，我们让均匀分布的方差与高斯分布一致
            # Var(Uniform) = (2*limit)^2 / 12 = limit^2 / 3
            # Var(Gaussian) = stdev^2
            # limit = stdev * sqrt(3)
            limit = stdev * np.sqrt(3)
            noise = np.random.uniform(-limit, limit, x.shape).astype(np.float32)

        elif self.noise_type == 'laplace':
            # 拉普拉斯分布: Laplace(0, b)
            # Var(Laplace) = 2 * b^2
            # b = stdev / sqrt(2)
            scale = stdev / np.sqrt(2)
            noise = np.random.laplace(0, scale, x.shape).astype(np.float32)

        else:
            raise ValueError(f"Unknown noise type: {self.noise_type}")

        x_plus_noise = x + noise
        x_tensor = torch.from_numpy(x_plus_noise).to(input_tensor.device).requires_grad_(True)

        # 2. 前向传播
        outputs = self.model(x_tensor)

        # 3. 反向传播
        if cls_idx is None:
            cls_idx = outputs.argmax(dim=1)

        one_hot = torch.zeros_like(outputs)
        if cls_idx.ndim == 0:
            cls_idx = cls_idx.repeat(self.smooth_grad_n)
        elif len(cls_idx) == 1:
            cls_idx = cls_idx.repeat(self.smooth_grad_n)

        one_hot.scatter_(1, cls_idx.view(-1, 1), 1.0)

        self.model.zero_grad()
        loss = torch.sum(one_hot * outputs)
        loss.backward()

        # 4. 获取数据
        attn_matrices = self.attn_matrix
        grad_attns = self.grad_attn

        if len(attn_matrices) == 0 or len(grad_attns) == 0:
            raise RuntimeError("GLM Error: No data captured.")

        attn_matrices.reverse()

        mask_list = []

        # 5. 计算 CAM
        attn_stack = torch.stack(attn_matrices, dim=0)
        grad_stack = torch.stack(grad_attns, dim=0)

        grad_stack = torch.nn.functional.relu(grad_stack)
        attn_stack = torch.sigmoid(attn_stack)
        mask_stack = grad_stack * attn_stack

        # 6. 聚合
        mask_stack = mask_stack[:, :, :, :, 1:]

        if self.head_fusion == 'sum':
            mask = mask_stack.sum(dim=(0, 2))
        else:
            mask = mask_stack.mean(dim=(0, 2))

        mask = Rearrange('b z (h w) -> b z h w', h=self.width, w=self.width)(mask)

        # 7. 平均
        final_mask = mask.mean(dim=0)

        # # 1.幂次锐化
        # final_mask = final_mask.pow(3)
        # final_mask = (final_mask - final_mask.min()) / (final_mask.max() - final_mask.min())

        # 2.动态阈值截断
        # 计算阈值：均值 + 0.5倍标准差 (系数可以调，越大越稀疏)
        threshold = final_mask.mean() + 0.5 * final_mask.std()

        # 低于阈值的置零 (Cut off the "green fog")
        final_mask[final_mask < threshold] = 0.0

        # 剩下的部分重新归一化 (Spread the rest)
        if final_mask.max() > 0:  # 防止全黑
            final_mask = (final_mask - final_mask.min()) / (final_mask.max() - final_mask.min())


        prediction = outputs.argmax(dim=1)[0]
        return prediction, final_mask