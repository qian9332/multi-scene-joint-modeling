"""
多场景联合建模主入口
Main Entry for Multi-Scene Joint Modeling

使用示例:
    python main.py --mode train --config configs/model_config.yaml
    python main.py --mode evaluate --checkpoint checkpoints/best_model.pt
    python main.py --mode serve --port 8080
"""

import argparse
import os
import sys
import yaml
import torch
import numpy as np
from datetime import datetime

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.backbone.models import create_model
from training.trainer import MultiSceneTrainer, MetricsLogger
from training.losses import CombinedLoss
from data.data_generator import MultiSceneDataGenerator, create_dataloaders
from evaluation.metrics import MultiSceneEvaluator
from inference.predictor import MultiScenePredictor


def set_seed(seed: int = 42):
    """设置随机种子"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(config_path: str) -> dict:
    """加载配置文件"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def train(args):
    """训练模式"""
    print("=" * 60)
    print("Multi-Scene Joint Modeling - Training Mode")
    print("=" * 60)
    
    # 加载配置
    config = load_config(args.config)
    
    # 设置随机种子
    set_seed(config.get("seed", 42))
    
    # 设备
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # 生成数据
    print("\nGenerating data...")
    generator = MultiSceneDataGenerator(
        num_users=config.get("num_users", 100000),
        num_items=config.get("num_items", 50000),
        seed=config.get("seed", 42)
    )
    
    train_data, val_data, test_data = generator.generate_train_val_test(
        num_train=config.get("num_train", 800000),
        num_val=config.get("num_val", 100000),
        num_test=config.get("num_test", 100000)
    )
    
    # 创建数据加载器
    train_loader, val_loader, test_loader = create_dataloaders(
        train_data, val_data, test_data,
        batch_size=config.get("batch_size", 8192)
    )
    
    # 创建模型
    print("\nCreating model...")
    task_configs = [
        {"name": "ctr", "tower_dim": 256, "output_dim": 1},
        {"name": "cvr", "tower_dim": 256, "output_dim": 1},
        {"name": "gmv", "tower_dim": 256, "output_dim": 1},
        {"name": "duration", "tower_dim": 256, "output_dim": 1}
    ]
    
    model = create_model(
        model_type=config.get("model_type", "ple"),
        input_dim=256,  # 特征维度
        task_configs=task_configs,
        num_experts=config.get("num_experts", 8),
        expert_dim=config.get("expert_dim", 256)
    )
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # 创建损失函数
    loss_fn = CombinedLoss(
        task_names=["ctr", "cvr", "gmv", "duration"],
        loss_weights={
            "ctr": 1.0, "cvr": 0.5, "gmv": 0.3, "duration": 0.2,
            "contrastive": 0.5, "scene_prior": 0.1
        }
    )
    
    # 创建训练器
    trainer = MultiSceneTrainer(
        model=model,
        config=config,
        device=device,
        loss_fn=loss_fn
    )
    
    # 添加回调
    callbacks = [MetricsLogger(log_dir=config.get("log_dir", "logs"))]
    
    # 训练
    print("\nStarting training...")
    history = trainer.fit(train_loader, val_loader, callbacks=callbacks)
    
    # 最终评估
    print("\nFinal evaluation on test set...")
    evaluator = MultiSceneEvaluator()
    
    model.eval()
    with torch.no_grad():
        for batch in test_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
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
            targets = {
                "ctr": batch["ctr_label"],
                "cvr": batch["cvr_label"],
                "gmv": batch["gmv_label"],
                "duration": batch["duration_label"]
            }
            
            outputs = model(inputs)
            if "outputs" in outputs:
                evaluator.add_batch(outputs["outputs"], targets, batch["scene_id"])
    
    results = evaluator.evaluate()
    
    print("\nTest Results:")
    print("-" * 40)
    for scene, metrics in results.items():
        if isinstance(metrics, dict):
            print(f"\n{scene.upper()}:")
            for metric, value in metrics.items():
                print(f"  {metric}: {value:.4f}")
    
    print("\nTraining completed!")
    return history


def evaluate(args):
    """评估模式"""
    print("=" * 60)
    print("Multi-Scene Joint Modeling - Evaluation Mode")
    print("=" * 60)
    
    # 加载配置
    config = load_config(args.config)
    
    # 设备
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 加载模型
    print(f"\nLoading model from {args.checkpoint}...")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    
    # 创建模型
    task_configs = [
        {"name": "ctr", "tower_dim": 256, "output_dim": 1},
        {"name": "cvr", "tower_dim": 256, "output_dim": 1},
        {"name": "gmv", "tower_dim": 256, "output_dim": 1},
        {"name": "duration", "tower_dim": 256, "output_dim": 1}
    ]
    
    model = create_model(
        model_type=config.get("model_type", "ple"),
        input_dim=256,
        task_configs=task_configs
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    
    # 生成测试数据
    print("\nGenerating test data...")
    generator = MultiSceneDataGenerator(
        num_users=config.get("num_users", 100000),
        num_items=config.get("num_items", 50000)
    )
    _, _, test_data = generator.generate_train_val_test(
        num_train=10000, num_val=10000, num_test=100000
    )
    
    # 评估
    evaluator = MultiSceneEvaluator()
    
    with torch.no_grad():
        for sample in test_data:
            # 构建输入
            inputs = {
                "user_id": torch.tensor([sample["user_id"]]).to(device),
                "user_age": torch.tensor([sample["user_age"]]).to(device),
                "user_gender": torch.tensor([sample["user_gender"]]).to(device),
                "user_consumption": torch.tensor([sample["user_consumption"]]).to(device),
                "user_history_items": torch.zeros(1, 50, dtype=torch.long).to(device),
                "item_id": torch.tensor([sample["item_id"]]).to(device),
                "category_id": torch.tensor([sample["category_id"]]).to(device),
                "brand_id": torch.tensor([sample["brand_id"]]).to(device),
                "price": torch.tensor([np.log1p(sample["price"])]).to(device),
                "scene_id": torch.tensor([sample["scene_id"]]).to(device)
            }
            targets = {
                "ctr": torch.tensor([sample["ctr_label"]]).to(device),
                "cvr": torch.tensor([sample["cvr_label"]]).to(device),
                "gmv": torch.tensor([np.log1p(sample["gmv_label"])]).to(device),
                "duration": torch.tensor([np.log1p(sample["duration_label"])]).to(device)
            }
            
            outputs = model(inputs)
            if "outputs" in outputs:
                evaluator.add_batch(
                    outputs["outputs"], targets,
                    torch.tensor([sample["scene_id"]])
                )
    
    results = evaluator.evaluate()
    
    print("\nEvaluation Results:")
    print("-" * 40)
    for scene, metrics in results.items():
        if isinstance(metrics, dict):
            print(f"\n{scene.upper()}:")
            for metric, value in metrics.items():
                print(f"  {metric}: {value:.4f}")
    
    return results


def serve(args):
    """服务模式"""
    print("=" * 60)
    print("Multi-Scene Joint Modeling - Serving Mode")
    print("=" * 60)
    
    # 加载配置
    config = load_config(args.config)
    
    # 设备
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 加载模型
    print(f"\nLoading model from {args.checkpoint}...")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    
    task_configs = [
        {"name": "ctr", "tower_dim": 256, "output_dim": 1},
        {"name": "cvr", "tower_dim": 256, "output_dim": 1},
        {"name": "gmv", "tower_dim": 256, "output_dim": 1},
        {"name": "duration", "tower_dim": 256, "output_dim": 1}
    ]
    
    model = create_model(
        model_type=config.get("model_type", "ple"),
        input_dim=256,
        task_configs=task_configs
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    
    # 创建预测器
    predictor = MultiScenePredictor(model, device)
    
    # 示例预测
    print("\nRunning sample predictions...")
    
    sample_requests = [
        {
            "user_features": {"user_id": 1, "age": 25, "gender": 1, "consumption": 2.5},
            "item_features": {"item_id": 100, "category_id": 5, "brand_id": 10, "price": 199},
            "scene": "search"
        },
        {
            "user_features": {"user_id": 2, "age": 35, "gender": 0, "consumption": 5.0},
            "item_features": {"item_id": 200, "category_id": 8, "brand_id": 20, "price": 599},
            "scene": "recommend"
        },
        {
            "user_features": {"user_id": 3, "age": 28, "gender": 1, "consumption": 3.0},
            "item_features": {"item_id": 300, "category_id": 12, "brand_id": 30, "price": 299},
            "scene": "ad"
        }
    ]
    
    for i, request in enumerate(sample_requests):
        predictions = predictor.predict(
            request["user_features"],
            request["item_features"],
            request["scene"]
        )
        print(f"\nRequest {i+1} ({request['scene']}):")
        for task, pred in predictions.items():
            print(f"  {task}: {pred:.4f}")
    
    # 延迟统计
    print("\nLatency Statistics:")
    stats = predictor.get_latency_stats()
    for scene, lat_stats in stats.items():
        print(f"\n{scene}:")
        for stat, value in lat_stats.items():
            print(f"  {stat}: {value:.2f} ms")
    
    print("\nServing mode completed!")


def main():
    parser = argparse.ArgumentParser(
        description="Multi-Scene Joint Modeling Framework"
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["train", "evaluate", "serve"],
        default="train",
        help="Running mode"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/model_config.yaml",
        help="Path to config file"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/best_model.pt",
        help="Path to model checkpoint"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Port for serving"
    )
    
    args = parser.parse_args()
    
    if args.mode == "train":
        train(args)
    elif args.mode == "evaluate":
        evaluate(args)
    elif args.mode == "serve":
        serve(args)


if __name__ == "__main__":
    main()
