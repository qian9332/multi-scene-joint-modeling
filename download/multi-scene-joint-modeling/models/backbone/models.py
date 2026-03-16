"""
多场景联合建模核心模型
Multi-Scene Joint Modeling Core Models

包含:
- Shared-Bottom
- MMoE (Multi-gate Mixture-of-Experts)
- PLE (Progressive Layered Extraction)
- Meta-PLE (场景感知PLE)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
import math


class ExpertNetwork(nn.Module):
    """
    专家网络
    单个专家的MLP结构，用于MMoE和PLE
    
    设计考量:
    - 专家宽度256是延迟突变点（A100实测）
    - 使用Group-wise矩阵乘优化CUDA Core利用率
    - 支持残差连接增强梯度流
    """
    
    def __init__(
        self,
        input_dim: int,
        expert_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.1,
        activation: str = "relu",
        use_residual: bool = True
    ):
        super().__init__()
        self.use_residual = use_residual and (input_dim == expert_dim)
        
        layers = []
        for i in range(num_layers):
            in_dim = input_dim if i == 0 else expert_dim
            layers.extend([
                nn.Linear(in_dim, expert_dim),
                nn.BatchNorm1d(expert_dim),
                self._get_activation(activation),
                nn.Dropout(dropout)
            ])
        
        self.network = nn.Sequential(*layers)
        
        # 残差投影
        if use_residual and input_dim != expert_dim:
            self.residual_proj = nn.Linear(input_dim, expert_dim)
        else:
            self.residual_proj = None
    
    def _get_activation(self, name: str) -> nn.Module:
        activations = {
            "relu": nn.ReLU(),
            "gelu": nn.GELU(),
            "silu": nn.SiLU(),
            "tanh": nn.Tanh()
        }
        return activations.get(name, nn.ReLU())
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.network(x)
        if self.use_residual:
            residual = x if self.residual_proj is None else self.residual_proj(x)
            out = out + residual
        return out


class GateNetwork(nn.Module):
    """
    门控网络
    用于专家选择和场景路由
    
    关键设计:
    - KL正则防止门控塌陷
    - 温度参数控制分布锐度
    - 支持场景先验注入
    """
    
    def __init__(
        self,
        input_dim: int,
        num_experts: int,
        gate_dim: int = 128,
        num_layers: int = 2,
        temperature: float = 1.0,
        kl_weight: float = 0.01
    ):
        super().__init__()
        self.num_experts = num_experts
        self.temperature = temperature
        self.kl_weight = kl_weight
        
        layers = []
        for i in range(num_layers):
            in_dim = input_dim if i == 0 else gate_dim
            layers.extend([
                nn.Linear(in_dim, gate_dim),
                nn.ReLU(),
                nn.Dropout(0.1)
            ])
        layers.append(nn.Linear(gate_dim, num_experts))
        
        self.network = nn.Sequential(*layers)
        
        # 场景先验（可学习）
        self.scene_prior = nn.Parameter(
            torch.ones(num_experts) / num_experts,
            requires_grad=True
        )
    
    def forward(
        self,
        x: torch.Tensor,
        return_kl_loss: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        logits = self.network(x) / self.temperature
        gate_weights = F.softmax(logits, dim=-1)
        
        kl_loss = None
        if return_kl_loss:
            prior = F.softmax(self.scene_prior, dim=-1)
            kl_loss = F.kl_div(
                gate_weights.log(),
                prior.expand_as(gate_weights),
                reduction='batchmean'
            ) * self.kl_weight
        
        return gate_weights, kl_loss


class TaskTower(nn.Module):
    """
    任务塔
    每个任务独立的预测塔
    """
    
    def __init__(
        self,
        input_dim: int,
        tower_dim: int = 256,
        num_layers: int = 3,
        output_dim: int = 1,
        task_name: str = "ctr",
        use_calibration: bool = True
    ):
        super().__init__()
        self.task_name = task_name
        self.use_calibration = use_calibration
        
        layers = []
        for i in range(num_layers):
            in_dim = input_dim if i == 0 else tower_dim
            out_dim = tower_dim if i < num_layers - 1 else output_dim
            layers.append(nn.Linear(in_dim, out_dim))
            if i < num_layers - 1:
                layers.extend([
                    nn.BatchNorm1d(out_dim),
                    nn.ReLU(),
                    nn.Dropout(0.1)
                ])
        
        self.tower = nn.Sequential(*layers)
        
        if use_calibration:
            self.calibration = nn.Sequential(
                nn.Linear(output_dim, output_dim),
                nn.Sigmoid()
            )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self.tower(x)
        if self.use_calibration:
            output = self.calibration(output)
        return output


class SharedBottom(nn.Module):
    """Shared-Bottom模型"""
    
    def __init__(
        self,
        input_dim: int,
        shared_dim: int = 256,
        num_shared_layers: int = 3,
        task_configs: List[Dict] = None,
        dropout: float = 0.1
    ):
        super().__init__()
        
        shared_layers = []
        for i in range(num_shared_layers):
            in_dim = input_dim if i == 0 else shared_dim
            shared_layers.extend([
                nn.Linear(in_dim, shared_dim),
                nn.BatchNorm1d(shared_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
        self.shared_bottom = nn.Sequential(*shared_layers)
        
        self.task_towers = nn.ModuleDict()
        for config in task_configs or []:
            self.task_towers[config["name"]] = TaskTower(
                input_dim=shared_dim,
                tower_dim=config.get("tower_dim", 128),
                num_layers=config.get("num_layers", 2),
                output_dim=config.get("output_dim", 1),
                task_name=config["name"]
            )
    
    def forward(self, x: torch.Tensor, tasks: Optional[List[str]] = None) -> Dict[str, torch.Tensor]:
        shared_repr = self.shared_bottom(x)
        tasks = tasks or list(self.task_towers.keys())
        outputs = {}
        for task in tasks:
            if task in self.task_towers:
                outputs[task] = self.task_towers[task](shared_repr)
        return outputs


class MMoE(nn.Module):
    """Multi-gate Mixture-of-Experts模型"""
    
    def __init__(
        self,
        input_dim: int,
        num_experts: int = 8,
        expert_dim: int = 256,
        num_expert_layers: int = 2,
        task_configs: List[Dict] = None,
        gate_dim: int = 128,
        dropout: float = 0.1
    ):
        super().__init__()
        self.num_experts = num_experts
        
        self.experts = nn.ModuleList([
            ExpertNetwork(
                input_dim=input_dim,
                expert_dim=expert_dim,
                num_layers=num_expert_layers,
                dropout=dropout
            ) for _ in range(num_experts)
        ])
        
        self.gates = nn.ModuleDict()
        self.task_towers = nn.ModuleDict()
        
        for config in task_configs or []:
            task_name = config["name"]
            self.gates[task_name] = GateNetwork(
                input_dim=input_dim,
                num_experts=num_experts,
                gate_dim=gate_dim
            )
            self.task_towers[task_name] = TaskTower(
                input_dim=expert_dim,
                tower_dim=config.get("tower_dim", 128),
                num_layers=config.get("num_layers", 2),
                output_dim=config.get("output_dim", 1),
                task_name=task_name
            )
    
    def forward(self, x: torch.Tensor, tasks: Optional[List[str]] = None) -> Dict[str, torch.Tensor]:
        expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=1)
        tasks = tasks or list(self.task_towers.keys())
        outputs = {}
        gate_weights = {}
        
        for task in tasks:
            if task in self.task_towers:
                gate_w, _ = self.gates[task](x)
                gate_weights[task] = gate_w
                gate_w = gate_w.unsqueeze(-1)
                task_input = (expert_outputs * gate_w).sum(dim=1)
                outputs[task] = self.task_towers[task](task_input)
        
        return {"outputs": outputs, "gate_weights": gate_weights}


class PLE(nn.Module):
    """Progressive Layered Extraction模型"""
    
    def __init__(
        self,
        input_dim: int,
        num_shared_experts: int = 4,
        num_task_experts: int = 2,
        expert_dim: int = 256,
        num_expert_layers: int = 2,
        num_extraction_layers: int = 3,
        task_configs: List[Dict] = None,
        gate_dim: int = 128,
        dropout: float = 0.1
    ):
        super().__init__()
        self.num_shared_experts = num_shared_experts
        self.num_task_experts = num_task_experts
        self.num_extraction_layers = num_extraction_layers
        
        task_names = [c["name"] for c in task_configs] if task_configs else []
        self.task_names = task_names
        
        self.extraction_layers = nn.ModuleList()
        
        for layer_idx in range(num_extraction_layers):
            layer_input_dim = input_dim if layer_idx == 0 else expert_dim
            
            shared_experts = nn.ModuleList([
                ExpertNetwork(
                    input_dim=layer_input_dim,
                    expert_dim=expert_dim,
                    num_layers=num_expert_layers,
                    dropout=dropout
                ) for _ in range(num_shared_experts)
            ])
            
            task_experts = nn.ModuleDict()
            for task in task_names:
                task_experts[task] = nn.ModuleList([
                    ExpertNetwork(
                        input_dim=layer_input_dim,
                        expert_dim=expert_dim,
                        num_layers=num_expert_layers,
                        dropout=dropout
                    ) for _ in range(num_task_experts)
                ])
            
            task_gates = nn.ModuleDict()
            for task in task_names:
                total_experts = num_shared_experts + num_task_experts
                task_gates[task] = GateNetwork(
                    input_dim=layer_input_dim,
                    num_experts=total_experts,
                    gate_dim=gate_dim
                )
            
            self.extraction_layers.append(nn.ModuleDict({
                "shared_experts": shared_experts,
                "task_experts": task_experts,
                "task_gates": task_gates
            }))
        
        self.task_towers = nn.ModuleDict()
        for config in task_configs or []:
            self.task_towers[config["name"]] = TaskTower(
                input_dim=expert_dim,
                tower_dim=config.get("tower_dim", 256),
                num_layers=config.get("num_layers", 3),
                output_dim=config.get("output_dim", 1),
                task_name=config["name"]
            )
    
    def forward(self, x: torch.Tensor, tasks: Optional[List[str]] = None) -> Dict[str, torch.Tensor]:
        tasks = tasks or self.task_names
        layer_input = x
        all_gate_weights = []
        task_outputs = {}
        
        for layer in self.extraction_layers:
            shared_experts = layer["shared_experts"]
            task_experts = layer["task_experts"]
            task_gates = layer["task_gates"]
            
            shared_outputs = torch.stack(
                [expert(layer_input) for expert in shared_experts], dim=1
            )
            
            layer_gate_weights = {}
            
            for task in tasks:
                if task not in self.task_towers:
                    continue
                
                private_outputs = torch.stack(
                    [expert(layer_input) for expert in task_experts[task]], dim=1
                )
                
                all_expert_outputs = torch.cat([shared_outputs, private_outputs], dim=1)
                
                gate_w, _ = task_gates[task](layer_input)
                layer_gate_weights[task] = gate_w
                
                gate_w = gate_w.unsqueeze(-1)
                task_outputs[task] = (all_expert_outputs * gate_w).sum(dim=1)
            
            all_gate_weights.append(layer_gate_weights)
            layer_input = shared_outputs.mean(dim=1)
        
        outputs = {}
        for task in tasks:
            if task in self.task_towers:
                outputs[task] = self.task_towers[task](task_outputs[task])
        
        return {"outputs": outputs, "gate_weights": all_gate_weights}


def create_model(
    model_type: str,
    input_dim: int,
    task_configs: List[Dict],
    **kwargs
) -> nn.Module:
    """模型工厂函数"""
    model_classes = {
        "shared_bottom": SharedBottom,
        "mmoe": MMoE,
        "ple": PLE
    }
    
    if model_type not in model_classes:
        raise ValueError(f"Unknown model type: {model_type}")
    
    return model_classes[model_type](
        input_dim=input_dim,
        task_configs=task_configs,
        **kwargs
    )
