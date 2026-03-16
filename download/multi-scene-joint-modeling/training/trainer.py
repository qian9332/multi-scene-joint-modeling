"""
多场景联合建模训练器
Multi-Scene Joint Modeling Trainer

支持:
- 分布式训练
- 混合精度
- 梯度投影
- 多任务学习
- 早停与检查点
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from typing import Dict, List, Optional, Tuple, Callable
import numpy as np
from tqdm import tqdm
import os
import json
from datetime import datetime

from .losses import CombinedLoss
from .gradient_projection import GradientProjection


class MultiSceneTrainer:
    """
    多场景联合建模训练器
    
    核心功能:
    - 多任务训练
    - 梯度投影
    - 混合精度
    - 分布式支持
    """
    
    def __init__(
        self,
        model: nn.Module,
        config: Dict,
        device: str = "cuda",
        loss_fn: Optional[nn.Module] = None
    ):
        """
        Args:
            model: 模型
            config: 配置字典
            device: 设备
            loss_fn: 损失函数
        """
        self.model = model.to(device)
        self.config = config
        self.device = device
        
        # 训练配置
        self.batch_size = config.get("batch_size", 8192)
        self.num_epochs = config.get("num_epochs", 10)
        self.learning_rate = config.get("learning_rate", 0.001)
        self.weight_decay = config.get("weight_decay", 0.01)
        self.max_grad_norm = config.get("max_grad_norm", 5.0)
        self.accumulation_steps = config.get("accumulation_steps", 4)
        
        # 损失函数
        self.loss_fn = loss_fn or CombinedLoss(
            task_names=["ctr", "cvr", "gmv", "duration"],
            loss_weights={
                "ctr": 1.0,
                "cvr": 0.5,
                "gmv": 0.3,
                "duration": 0.2,
                "contrastive": 0.5,
                "scene_prior": 0.1
            }
        )
        
        # 优化器
        self.optimizer = self._create_optimizer()
        
        # 学习率调度器
        self.scheduler = self._create_scheduler()
        
        # 梯度投影
        self.gradient_projection = GradientProjection(
            num_scenes=3,
            conflict_threshold=config.get("conflict_threshold", 0.2)
        )
        
        # 混合精度
        self.use_amp = config.get("mixed_precision", True)
        self.scaler = GradScaler() if self.use_amp else None
        
        # 早停
        self.patience = config.get("patience", 5)
        self.best_val_loss = float("inf")
        self.patience_counter = 0
        
        # 检查点
        self.checkpoint_dir = config.get("checkpoint_dir", "checkpoints")
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        
        # 日志
        self.history = {
            "train_loss": [],
            "val_loss": [],
            "metrics": []
        }
    
    def _create_optimizer(self) -> optim.Optimizer:
        """创建优化器"""
        optimizer_type = self.config.get("optimizer", "adamw")
        
        if optimizer_type == "adamw":
            return optim.AdamW(
                self.model.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
                betas=(0.9, 0.999)
            )
        elif optimizer_type == "adam":
            return optim.Adam(
                self.model.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay
            )
        elif optimizer_type == "sgd":
            return optim.SGD(
                self.model.parameters(),
                lr=self.learning_rate,
                momentum=0.9,
                weight_decay=self.weight_decay
            )
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_type}")
    
    def _create_scheduler(self) -> optim.lr_scheduler._LRScheduler:
        """创建学习率调度器"""
        scheduler_type = self.config.get("scheduler", "cosine")
        
        if scheduler_type == "cosine":
            return optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.num_epochs,
                eta_min=self.learning_rate * 0.01
            )
        elif scheduler_type == "cosine_warmup":
            # 带预热的余弦退火
            return optim.lr_scheduler.CosineAnnealingWarmRestarts(
                self.optimizer,
                T_0=10,
                T_mult=2,
                eta_min=self.learning_rate * 0.01
            )
        elif scheduler_type == "step":
            return optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=5,
                gamma=0.5
            )
        else:
            return None
    
    def _prepare_batch(self, batch: Dict) -> Tuple[Dict, Dict]:
        """准备批次数据"""
        # 移动到设备
        batch = {k: v.to(self.device) for k, v in batch.items()}
        
        # 构建输入
        inputs = {
            "user_id": batch["user_id"],
            "user_age": batch["user_age"],
            "user_gender": batch["user_gender"],
            "user_consumption": batch["user_consumption"],
            "user_history_items": batch["user_history_items"],
            "item_id": batch["item_id"],
            "category_id": batch["category_id"],
            "brand_id": batch["brand_id"],
            "price": batch["price"],
            "scene_id": batch["scene_id"]
        }
        
        # 构建标签
        targets = {
            "ctr": batch["ctr_label"],
            "cvr": batch["cvr_label"],
            "gmv": batch["gmv_label"],
            "duration": batch["duration_label"]
        }
        
        return inputs, targets
    
    def _forward_pass(
        self,
        inputs: Dict,
        targets: Dict
    ) -> Tuple[torch.Tensor, Dict]:
        """前向传播"""
        # 模型前向
        outputs = self.model(inputs)
        
        # 计算损失
        loss, loss_dict = self.loss_fn(
            predictions=outputs.get("outputs", outputs),
            targets=targets,
            scene_gate_weights=outputs.get("scene_weights"),
            query_features=outputs.get("query_features"),
            key_features=outputs.get("key_features")
        )
        
        return loss, loss_dict
    
    def _backward_pass(
        self,
        loss: torch.Tensor,
        step: int
    ):
        """反向传播"""
        # 梯度累积
        loss = loss / self.accumulation_steps
        
        if self.use_amp:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()
        
        # 每accumulation_steps步更新一次
        if (step + 1) % self.accumulation_steps == 0:
            # 梯度裁剪
            if self.use_amp:
                self.scaler.unscale_(self.optimizer)
            
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.max_grad_norm
            )
            
            # 优化器步进
            if self.use_amp:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()
            
            # 清空梯度
            self.optimizer.zero_grad()
    
    def train_epoch(
        self,
        train_loader: DataLoader,
        epoch: int
    ) -> Dict[str, float]:
        """训练一个epoch"""
        self.model.train()
        
        total_loss = 0.0
        loss_components = defaultdict(float)
        num_batches = 0
        
        progress_bar = tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{self.num_epochs}",
            leave=False
        )
        
        for step, batch in enumerate(progress_bar):
            inputs, targets = self._prepare_batch(batch)
            
            # 混合精度前向
            with autocast(enabled=self.use_amp):
                loss, loss_dict = self._forward_pass(inputs, targets)
            
            # 反向传播
            self._backward_pass(loss, step)
            
            # 累积统计
            total_loss += loss.item()
            for k, v in loss_dict.items():
                loss_components[k] += v
            num_batches += 1
            
            # 更新进度条
            progress_bar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "lr": f"{self.optimizer.param_groups[0]['lr']:.6f}"
            })
        
        # 计算平均
        avg_loss = total_loss / num_batches
        avg_components = {k: v / num_batches for k, v in loss_components.items()}
        
        return {"loss": avg_loss, **avg_components}
    
    @torch.no_grad()
    def validate(
        self,
        val_loader: DataLoader
    ) -> Dict[str, float]:
        """验证"""
        self.model.eval()
        
        total_loss = 0.0
        all_predictions = defaultdict(list)
        all_targets = defaultdict(list)
        num_batches = 0
        
        for batch in tqdm(val_loader, desc="Validating", leave=False):
            inputs, targets = self._prepare_batch(batch)
            
            with autocast(enabled=self.use_amp):
                loss, loss_dict = self._forward_pass(inputs, targets)
            
            total_loss += loss.item()
            num_batches += 1
            
            # 收集预测和目标
            outputs = self.model(inputs)
            if "outputs" in outputs:
                for task, pred in outputs["outputs"].items():
                    all_predictions[task].append(pred.cpu())
                    all_targets[task].append(targets[task].cpu())
        
        # 计算指标
        metrics = self._compute_metrics(all_predictions, all_targets)
        
        return {
            "loss": total_loss / num_batches,
            **metrics
        }
    
    def _compute_metrics(
        self,
        predictions: Dict[str, List[torch.Tensor]],
        targets: Dict[str, List[torch.Tensor]]
    ) -> Dict[str, float]:
        """计算评估指标"""
        metrics = {}
        
        for task in ["ctr", "cvr"]:
            if task in predictions and len(predictions[task]) > 0:
                pred = torch.cat(predictions[task]).numpy()
                target = torch.cat(targets[task]).numpy()
                
                # AUC
                from sklearn.metrics import roc_auc_score
                try:
                    auc = roc_auc_score(target, pred)
                    metrics[f"{task}_auc"] = auc
                except:
                    pass
                
                # LogLoss
                pred_prob = torch.sigmoid(torch.tensor(pred)).numpy()
                logloss = -np.mean(
                    target * np.log(pred_prob + 1e-8) +
                    (1 - target) * np.log(1 - pred_prob + 1e-8)
                )
                metrics[f"{task}_logloss"] = logloss
        
        return metrics
    
    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        callbacks: Optional[List] = None
    ) -> Dict:
        """
        完整训练流程
        
        Args:
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            callbacks: 回调函数列表
        
        Returns:
            history: 训练历史
        """
        print(f"Starting training on {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
        for epoch in range(self.num_epochs):
            # 训练
            train_metrics = self.train_epoch(train_loader, epoch)
            self.history["train_loss"].append(train_metrics["loss"])
            
            # 验证
            val_metrics = self.validate(val_loader)
            self.history["val_loss"].append(val_metrics["loss"])
            self.history["metrics"].append(val_metrics)
            
            # 学习率调度
            if self.scheduler:
                self.scheduler.step()
            
            # 打印
            print(f"\nEpoch {epoch + 1}/{self.num_epochs}")
            print(f"  Train Loss: {train_metrics['loss']:.4f}")
            print(f"  Val Loss: {val_metrics['loss']:.4f}")
            for k, v in val_metrics.items():
                if k != "loss":
                    print(f"  {k}: {v:.4f}")
            
            # 早停检查
            if val_metrics["loss"] < self.best_val_loss:
                self.best_val_loss = val_metrics["loss"]
                self.patience_counter = 0
                self._save_checkpoint(epoch, is_best=True)
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.patience:
                    print(f"\nEarly stopping at epoch {epoch + 1}")
                    break
            
            # 回调
            if callbacks:
                for callback in callbacks:
                    callback(epoch, train_metrics, val_metrics)
        
        return self.history
    
    def _save_checkpoint(self, epoch: int, is_best: bool = False):
        """保存检查点"""
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "best_val_loss": self.best_val_loss,
            "history": self.history
        }
        
        if self.scheduler:
            checkpoint["scheduler_state_dict"] = self.scheduler.state_dict()
        
        # 保存最新
        path = os.path.join(self.checkpoint_dir, "latest.pt")
        torch.save(checkpoint, path)
        
        # 保存最佳
        if is_best:
            path = os.path.join(self.checkpoint_dir, "best_model.pt")
            torch.save(checkpoint, path)
    
    def load_checkpoint(self, path: str):
        """加载检查点"""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        
        if self.scheduler and "scheduler_state_dict" in checkpoint:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        
        self.best_val_loss = checkpoint.get("best_val_loss", float("inf"))
        self.history = checkpoint.get("history", {})
        
        print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")


class TrainingCallback:
    """训练回调基类"""
    
    def __call__(
        self,
        epoch: int,
        train_metrics: Dict,
        val_metrics: Dict
    ):
        raise NotImplementedError


class MetricsLogger(TrainingCallback):
    """指标日志回调"""
    
    def __init__(self, log_dir: str = "logs"):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.log_file = os.path.join(
            log_dir,
            f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        )
        self.logs = []
    
    def __call__(
        self,
        epoch: int,
        train_metrics: Dict,
        val_metrics: Dict
    ):
        log_entry = {
            "epoch": epoch,
            "train": train_metrics,
            "val": val_metrics,
            "timestamp": datetime.now().isoformat()
        }
        self.logs.append(log_entry)
        
        with open(self.log_file, "w") as f:
            json.dump(self.logs, f, indent=2)


class EarlyStoppingCallback(TrainingCallback):
    """早停回调"""
    
    def __init__(
        self,
        patience: int = 5,
        min_delta: float = 0.0001,
        monitor: str = "val_loss"
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.monitor = monitor
        self.best_value = float("inf")
        self.counter = 0
        self.should_stop = False
    
    def __call__(
        self,
        epoch: int,
        train_metrics: Dict,
        val_metrics: Dict
    ):
        current = val_metrics.get("loss", float("inf"))
        
        if current < self.best_value - self.min_delta:
            self.best_value = current
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
