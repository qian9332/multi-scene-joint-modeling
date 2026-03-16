"""
多场景联合建模损失函数
Loss Functions for Multi-Scene Joint Modeling

包含:
- 多任务损失
- 对比学习损失
- 场景先验损失
- 校准损失
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
import math


class MultiTaskLoss(nn.Module):
    """
    多任务损失函数
    
    支持:
    - 动态不确定性加权 (Uncertainty Weighting)
    - 损失加权
    - 梯度混合
    """
    
    def __init__(
        self,
        task_names: List[str],
        loss_weights: Optional[Dict[str, float]] = None,
        use_uncertainty_weighting: bool = True
    ):
        """
        Args:
            task_names: 任务名称列表
            loss_weights: 损失权重字典
            use_uncertainty_weighting: 是否使用动态不确定性加权
        """
        super().__init__()
        self.task_names = task_names
        self.use_uncertainty_weighting = use_uncertainty_weighting
        
        # 固定权重
        self.loss_weights = loss_weights or {name: 1.0 for name in task_names}
        
        # 可学习的不确定性参数
        if use_uncertainty_weighting:
            self.log_vars = nn.Parameter(torch.zeros(len(task_names)))
    
    def forward(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Args:
            predictions: 各任务预测值
            targets: 各任务目标值
        
        Returns:
            total_loss: 总损失
            loss_dict: 各任务损失字典
        """
        total_loss = 0.0
        loss_dict = {}
        
        for i, task_name in enumerate(self.task_names):
            if task_name not in predictions or task_name not in targets:
                continue
            
            pred = predictions[task_name]
            target = targets[task_name]
            
            # 根据任务类型选择损失
            if task_name in ["ctr", "cvr"]:
                # 二分类任务：BCE损失
                loss = F.binary_cross_entropy_with_logits(
                    pred.squeeze(), target.float().squeeze()
                )
            elif task_name == "gmv":
                # GMV预测：MSE损失
                loss = F.mse_loss(pred.squeeze(), target.float().squeeze())
            elif task_name == "duration":
                # 时长预测：Smooth L1损失
                loss = F.smooth_l1_loss(pred.squeeze(), target.float().squeeze())
            else:
                # 默认BCE
                loss = F.binary_cross_entropy_with_logits(
                    pred.squeeze(), target.float().squeeze()
                )
            
            # 应用权重
            if self.use_uncertainty_weighting:
                # 动态不确定性加权
                # L_total = Σ (1/2σ²) * L_i + log(σ)
                precision = torch.exp(-self.log_vars[i])
                weighted_loss = precision * loss + self.log_vars[i]
            else:
                # 固定权重
                weight = self.loss_weights.get(task_name, 1.0)
                weighted_loss = weight * loss
            
            total_loss = total_loss + weighted_loss
            loss_dict[task_name] = loss.item()
        
        return total_loss, loss_dict


class ContrastiveLoss(nn.Module):
    """
    对比学习损失
    
    用于提取场景不变特征
    
    核心设计:
    - InfoNCE损失
    - 温度参数控制分布锐度
    - 支持动量队列扩展负例
    """
    
    def __init__(
        self,
        temperature: float = 0.07,
        queue_size: int = 65536,
        momentum: float = 0.995,
        feature_dim: int = 128
    ):
        """
        Args:
            temperature: 温度参数
            queue_size: 负例队列大小
            momentum: 动量更新系数
            feature_dim: 特征维度
        """
        super().__init__()
        self.temperature = temperature
        self.queue_size = queue_size
        self.momentum = momentum
        
        # 负例队列
        self.register_buffer(
            "queue",
            torch.randn(feature_dim, queue_size)
        )
        self.queue = F.normalize(self.queue, dim=0)
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))
    
    @torch.no_grad()
    def _momentum_update(self, encoder: nn.Module):
        """动量更新编码器"""
        for param_q, param_k in zip(encoder.parameters(), encoder.parameters()):
            param_k.data = param_k.data * self.momentum + param_q.data * (1 - self.momentum)
    
    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys: torch.Tensor):
        """更新负例队列"""
        batch_size = keys.shape[0]
        ptr = int(self.queue_ptr)
        
        # 替换队列中的元素
        if ptr + batch_size > self.queue_size:
            # 环形替换
            keys = keys.t()  # [feature_dim, batch_size]
            remaining = self.queue_size - ptr
            self.queue[:, ptr:] = keys[:, :remaining]
            self.queue[:, :batch_size - remaining] = keys[:, remaining:]
            ptr = batch_size - remaining
        else:
            self.queue[:, ptr:ptr + batch_size] = keys.t()
            ptr = (ptr + batch_size) % self.queue_size
        
        self.queue_ptr[0] = ptr
    
    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        encoder: Optional[nn.Module] = None
    ) -> torch.Tensor:
        """
        InfoNCE损失
        
        Args:
            query: 查询特征 [batch_size, feature_dim]
            key: 键特征 [batch_size, feature_dim]
            encoder: 编码器（用于动量更新）
        
        Returns:
            loss: 对比学习损失
        """
        batch_size = query.shape[0]
        
        # 归一化
        query = F.normalize(query, dim=1)
        key = F.normalize(key, dim=1)
        
        # 正样本相似度
        l_pos = torch.einsum('nc,nc->n', [query, key]).unsqueeze(-1)  # [batch_size, 1]
        
        # 负样本相似度（与队列）
        l_neg = torch.einsum('nc,ck->nk', [query, self.queue.clone().detach()])  # [batch_size, queue_size]
        
        # 拼接
        logits = torch.cat([l_pos, l_neg], dim=1)  # [batch_size, 1 + queue_size]
        
        # 应用温度
        logits /= self.temperature
        
        # 标签（正样本在第0位）
        labels = torch.zeros(batch_size, dtype=torch.long, device=query.device)
        
        # 交叉熵损失
        loss = F.cross_entropy(logits, labels)
        
        # 更新队列
        self._dequeue_and_enqueue(key)
        
        return loss


class ScenePriorLoss(nn.Module):
    """
    场景先验损失
    
    防止场景门控塌陷
    
    L_prior = KL(g_s || p_hist)
    """
    
    def __init__(
        self,
        num_scenes: int = 4,
        prior_smoothing: float = 0.1
    ):
        """
        Args:
            num_scenes: 场景数量
            prior_smoothing: 先验平滑系数
        """
        super().__init__()
        self.num_scenes = num_scenes
        self.prior_smoothing = prior_smoothing
        
        # 历史先验（可学习）
        self.register_buffer(
            "historical_prior",
            torch.ones(num_scenes) / num_scenes
        )
    
    def forward(
        self,
        gate_weights: torch.Tensor,
        update_prior: bool = False
    ) -> torch.Tensor:
        """
        Args:
            gate_weights: 门控权重 [batch_size, num_scenes]
            update_prior: 是否更新历史先验
        
        Returns:
            kl_loss: KL散度损失
        """
        # 平滑先验
        prior = (self.historical_prior + self.prior_smoothing)
        prior = prior / prior.sum()
        
        # 计算KL散度
        kl_loss = F.kl_div(
            gate_weights.log(),
            prior.expand_as(gate_weights),
            reduction='batchmean'
        )
        
        # 可选：更新历史先验
        if update_prior and self.training:
            with torch.no_grad():
                batch_mean = gate_weights.mean(dim=0)
                self.historical_prior = 0.99 * self.historical_prior + 0.01 * batch_mean
        
        return kl_loss


class CalibrationLoss(nn.Module):
    """
    校准损失
    
    用于pCTR/pCVR校准
    
    支持:
    - ECE (Expected Calibration Error)
    - Focal Calibration Loss
    """
    
    def __init__(
        self,
        num_bins: int = 20,
        calibration_type: str = "focal"
    ):
        """
        Args:
            num_bins: 分箱数量
            calibration_type: 校准类型 (focal, ece)
        """
        super().__init__()
        self.num_bins = num_bins
        self.calibration_type = calibration_type
    
    def compute_ece(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """
        计算Expected Calibration Error
        
        Args:
            predictions: 预测概率 [batch_size]
            targets: 真实标签 [batch_size]
        
        Returns:
            ece: ECE值
        """
        predictions = predictions.squeeze()
        targets = targets.squeeze()
        
        # 分箱
        bin_boundaries = torch.linspace(0, 1, self.num_bins + 1, device=predictions.device)
        
        ece = 0.0
        for i in range(self.num_bins):
            # 找到落在当前bin的样本
            in_bin = (predictions > bin_boundaries[i]) & (predictions <= bin_boundaries[i + 1])
            prop_in_bin = in_bin.float().mean()
            
            if prop_in_bin > 0:
                # 计算bin内的准确率和置信度
                accuracy_in_bin = targets[in_bin].float().mean()
                avg_confidence_in_bin = predictions[in_bin].mean()
                
                # 累加ECE
                ece = ece + torch.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
        
        return ece
    
    def focal_calibration_loss(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        gamma: float = 2.0
    ) -> torch.Tensor:
        """
        Focal Calibration Loss
        
        Args:
            predictions: 预测logits [batch_size]
            targets: 真实标签 [batch_size]
            gamma: focal参数
        
        Returns:
            loss: 校准损失
        """
        predictions = predictions.squeeze()
        targets = targets.squeeze().float()
        
        # 计算概率
        probs = torch.sigmoid(predictions)
        
        # Focal权重
        focal_weight = torch.where(
            targets == 1,
            (1 - probs) ** gamma,
            probs ** gamma
        )
        
        # BCE损失
        bce = F.binary_cross_entropy_with_logits(predictions, targets, reduction='none')
        
        # 加权
        loss = (focal_weight * bce).mean()
        
        return loss
    
    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor
    ) -> Tuple[torch.Tensor, float]:
        """
        Args:
            predictions: 预测值
            targets: 目标值
        
        Returns:
            loss: 校准损失
            ece: ECE值
        """
        if self.calibration_type == "focal":
            loss = self.focal_calibration_loss(predictions, targets)
        else:
            loss = self.compute_ece(predictions, targets)
        
        ece = self.compute_ece(torch.sigmoid(predictions), targets)
        
        return loss, ece.item()


class NegativeTransferLoss(nn.Module):
    """
    负迁移检测损失
    
    用于评估新增场景对旧场景的负迁移程度
    """
    
    def __init__(
        self,
        old_scene_weight: float = 1.2,
        negative_transfer_threshold: float = 0.02
    ):
        """
        Args:
            old_scene_weight: 旧场景权重
            negative_transfer_threshold: 负迁移阈值
        """
        super().__init__()
        self.old_scene_weight = old_scene_weight
        self.negative_transfer_threshold = negative_transfer_threshold
    
    def compute_transfer_score(
        self,
        old_scene_loss: float,
        baseline_old_loss: float
    ) -> float:
        """
        计算迁移得分
        
        Args:
            old_scene_loss: 旧场景当前损失
            baseline_old_loss: 旧场景基线损失
        
        Returns:
            score: 迁移得分（负值表示负迁移）
        """
        relative_change = (old_scene_loss - baseline_old_loss) / baseline_old_loss
        return -relative_change  # 负值表示负迁移
    
    def forward(
        self,
        old_scene_losses: Dict[str, float],
        baseline_losses: Dict[str, float]
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Args:
            old_scene_losses: 各旧场景损失
            baseline_losses: 基线损失
        
        Returns:
            penalty: 负迁移惩罚
            transfer_scores: 各场景迁移得分
        """
        penalty = 0.0
        transfer_scores = {}
        
        for scene_name, loss in old_scene_losses.items():
            if scene_name in baseline_losses:
                score = self.compute_transfer_score(loss, baseline_losses[scene_name])
                transfer_scores[scene_name] = score
                
                # 如果检测到负迁移，增加惩罚
                if score < -self.negative_transfer_threshold:
                    penalty += self.old_scene_weight * abs(score)
        
        return torch.tensor(penalty, requires_grad=True), transfer_scores


class CombinedLoss(nn.Module):
    """
    组合损失函数
    
    整合所有损失组件
    """
    
    def __init__(
        self,
        task_names: List[str],
        loss_weights: Dict[str, float],
        use_contrastive: bool = True,
        use_scene_prior: bool = True,
        use_calibration: bool = True,
        feature_dim: int = 128,
        num_scenes: int = 4
    ):
        """
        Args:
            task_names: 任务名称列表
            loss_weights: 损失权重
            use_contrastive: 是否使用对比学习损失
            use_scene_prior: 是否使用场景先验损失
            use_calibration: 是否使用校准损失
            feature_dim: 特征维度
            num_scenes: 场景数量
        """
        super().__init__()
        
        self.task_names = task_names
        self.loss_weights = loss_weights
        
        # 多任务损失
        self.multi_task_loss = MultiTaskLoss(
            task_names=task_names,
            loss_weights=loss_weights,
            use_uncertainty_weighting=True
        )
        
        # 对比学习损失
        self.use_contrastive = use_contrastive
        if use_contrastive:
            self.contrastive_loss = ContrastiveLoss(
                feature_dim=feature_dim
            )
        
        # 场景先验损失
        self.use_scene_prior = use_scene_prior
        if use_scene_prior:
            self.scene_prior_loss = ScenePriorLoss(
                num_scenes=num_scenes
            )
        
        # 校准损失
        self.use_calibration = use_calibration
        if use_calibration:
            self.calibration_loss = CalibrationLoss()
    
    def forward(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        scene_gate_weights: Optional[torch.Tensor] = None,
        query_features: Optional[torch.Tensor] = None,
        key_features: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Args:
            predictions: 各任务预测
            targets: 各任务目标
            scene_gate_weights: 场景门控权重
            query_features: 查询特征（对比学习）
            key_features: 键特征（对比学习）
        
        Returns:
            total_loss: 总损失
            loss_dict: 各损失分量
        """
        loss_dict = {}
        
        # 1. 多任务损失
        mt_loss, mt_loss_dict = self.multi_task_loss(predictions, targets)
        loss_dict.update(mt_loss_dict)
        total_loss = mt_loss
        
        # 2. 对比学习损失
        if self.use_contrastive and query_features is not None and key_features is not None:
            cl_loss = self.contrastive_loss(query_features, key_features)
            total_loss = total_loss + self.loss_weights.get("contrastive", 0.5) * cl_loss
            loss_dict["contrastive"] = cl_loss.item()
        
        # 3. 场景先验损失
        if self.use_scene_prior and scene_gate_weights is not None:
            sp_loss = self.scene_prior_loss(scene_gate_weights)
            total_loss = total_loss + self.loss_weights.get("scene_prior", 0.1) * sp_loss
            loss_dict["scene_prior"] = sp_loss.item()
        
        # 4. 校准损失（仅对CTR/CVR）
        if self.use_calibration:
            for task in ["ctr", "cvr"]:
                if task in predictions and task in targets:
                    cal_loss, ece = self.calibration_loss(
                        predictions[task], targets[task]
                    )
                    loss_dict[f"{task}_ece"] = ece
        
        loss_dict["total"] = total_loss.item()
        
        return total_loss, loss_dict
