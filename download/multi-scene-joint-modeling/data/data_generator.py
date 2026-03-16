"""
多场景数据生成器
Multi-Scene Data Generator

生成模拟的搜索、广告、推荐三场景数据
支持用户行为序列、场景特征、多任务标签
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Optional, Tuple
import random
from collections import defaultdict


class MultiSceneDataGenerator:
    """
    多场景数据生成器
    
    生成模拟数据用于训练和测试
    
    特点:
    - 支持搜索、广告、推荐三场景
    - 生成用户行为序列
    - 多任务标签（CTR, CVR, GMV, 时长）
    - 场景间数据分布差异
    """
    
    def __init__(
        self,
        num_users: int = 100000,
        num_items: int = 50000,
        num_categories: int = 1000,
        num_brands: int = 5000,
        num_scenes: int = 3,
        max_history_len: int = 50,
        seed: int = 42
    ):
        """
        Args:
            num_users: 用户数量
            num_items: 商品数量
            num_categories: 类目数量
            num_brands: 品牌数量
            num_scenes: 场景数量
            max_history_len: 最大历史序列长度
            seed: 随机种子
        """
        np.random.seed(seed)
        random.seed(seed)
        
        self.num_users = num_users
        self.num_items = num_items
        self.num_categories = num_categories
        self.num_brands = num_brands
        self.num_scenes = num_scenes
        self.max_history_len = max_history_len
        
        # 场景名称
        self.scene_names = ["search", "ad", "recommend"]
        
        # 生成用户画像
        self.user_profiles = self._generate_user_profiles()
        
        # 生成商品属性
        self.item_attributes = self._generate_item_attributes()
        
        # 生成场景分布参数
        self.scene_params = self._generate_scene_params()
    
    def _generate_user_profiles(self) -> Dict:
        """生成用户画像"""
        profiles = {
            "user_id": np.arange(self.num_users),
            "age": np.random.randint(18, 60, self.num_users),
            "gender": np.random.randint(0, 2, self.num_users),  # 0: female, 1: male
            "consumption_level": np.random.exponential(2.0, self.num_users),  # 消费力
            "activity_level": np.random.exponential(1.0, self.num_users),  # 活跃度
        }
        
        # 用户兴趣向量（潜在因子）
        profiles["interest_vector"] = np.random.randn(self.num_users, 32)
        
        return profiles
    
    def _generate_item_attributes(self) -> Dict:
        """生成商品属性"""
        attributes = {
            "item_id": np.arange(self.num_items),
            "category_id": np.random.randint(0, self.num_categories, self.num_items),
            "brand_id": np.random.randint(0, self.num_brands, self.num_items),
            "price": np.exp(np.random.randn(self.num_items) * 1.5),  # 对数正态分布
            "sales_count": np.random.exponential(100, self.num_items),
        }
        
        # 商品特征向量
        attributes["feature_vector"] = np.random.randn(self.num_items, 32)
        
        return attributes
    
    def _generate_scene_params(self) -> Dict:
        """
        生成场景分布参数
        
        不同场景有不同的:
        - CTR基准
        - CVR基准
        - 用户行为模式
        """
        params = {
            "search": {
                "base_ctr": 0.05,
                "base_cvr": 0.02,
                "price_sensitivity": 0.3,
                "intent_strength": 0.8,  # 搜索意图强
            },
            "ad": {
                "base_ctr": 0.03,
                "base_cvr": 0.015,
                "price_sensitivity": 0.5,
                "intent_strength": 0.4,  # 广告意图中等
            },
            "recommend": {
                "base_ctr": 0.08,
                "base_cvr": 0.025,
                "price_sensitivity": 0.2,
                "intent_strength": 0.3,  # 推荐意图弱（被动）
            }
        }
        return params
    
    def _generate_user_history(
        self,
        user_id: int,
        num_interactions: int = 50
    ) -> Dict:
        """生成用户历史行为序列"""
        # 用户兴趣
        user_interest = self.user_profiles["interest_vector"][user_id]
        user_consumption = self.user_profiles["consumption_level"][user_id]
        
        # 根据兴趣选择商品
        item_features = self.item_attributes["feature_vector"]
        affinity = np.dot(item_features, user_interest)
        
        # 加入随机性
        affinity += np.random.randn(self.num_items) * 0.5
        
        # 选择top-k商品
        top_items = np.argsort(affinity)[-num_interactions:]
        
        # 生成行为序列
        history = {
            "item_ids": top_items,
            "category_ids": self.item_attributes["category_id"][top_items],
            "timestamps": np.sort(np.random.randint(0, 86400 * 7, num_interactions)),
            "scene_ids": np.random.randint(0, 3, num_interactions),
            "actions": np.random.choice(
                ["click", "cart", "purchase"],
                num_interactions,
                p=[0.7, 0.2, 0.1]
            )
        }
        
        return history
    
    def _compute_ctr(
        self,
        user_id: int,
        item_id: int,
        scene: str
    ) -> float:
        """计算CTR"""
        # 基准CTR
        base_ctr = self.scene_params[scene]["base_ctr"]
        
        # 用户-商品亲和度
        user_interest = self.user_profiles["interest_vector"][user_id]
        item_feature = self.item_attributes["feature_vector"][item_id]
        affinity = np.dot(user_interest, item_feature) / 10.0  # 归一化
        
        # 价格敏感度
        price = self.item_attributes["price"][item_id]
        consumption = self.user_profiles["consumption_level"][user_id]
        price_factor = np.exp(-price / (consumption * 100 + 1))
        
        # 场景意图强度
        intent = self.scene_params[scene]["intent_strength"]
        
        # 综合CTR
        ctr = base_ctr * (1 + 0.5 * affinity) * price_factor * (0.8 + 0.4 * intent)
        
        # 加入噪声
        ctr = ctr * (1 + np.random.randn() * 0.1)
        
        return np.clip(ctr, 0.001, 0.5)
    
    def _compute_cvr(
        self,
        user_id: int,
        item_id: int,
        scene: str
    ) -> float:
        """计算CVR"""
        base_cvr = self.scene_params[scene]["base_cvr"]
        
        # 用户消费力
        consumption = self.user_profiles["consumption_level"][user_id]
        
        # 商品价格
        price = self.item_attributes["price"][item_id]
        
        # 价格匹配度
        price_match = np.exp(-abs(np.log(price + 1) - np.log(consumption * 50 + 1)))
        
        # 综合CVR
        cvr = base_cvr * price_match * (1 + np.random.randn() * 0.1)
        
        return np.clip(cvr, 0.001, 0.3)
    
    def generate_sample(
        self,
        user_id: Optional[int] = None,
        scene: Optional[str] = None
    ) -> Dict:
        """生成单个样本"""
        # 随机选择用户和场景
        if user_id is None:
            user_id = np.random.randint(0, self.num_users)
        if scene is None:
            scene = np.random.choice(self.scene_names)
        
        # 随机选择商品
        item_id = np.random.randint(0, self.num_items)
        
        # 获取属性
        category_id = self.item_attributes["category_id"][item_id]
        brand_id = self.item_attributes["brand_id"][item_id]
        price = self.item_attributes["price"][item_id]
        
        # 用户属性
        age = self.user_profiles["age"][user_id]
        gender = self.user_profiles["gender"][user_id]
        consumption = self.user_profiles["consumption_level"][user_id]
        
        # 生成历史
        history = self._generate_user_history(user_id, 20)
        
        # 计算标签
        ctr = self._compute_ctr(user_id, item_id, scene)
        cvr = self._compute_cvr(user_id, item_id, scene)
        
        # 生成二值标签
        click = 1 if np.random.random() < ctr else 0
        conversion = 1 if click and np.random.random() < cvr else 0
        
        # GMV
        gmv = price * conversion if conversion else 0
        
        # 停留时长（秒）
        duration = np.random.exponential(30) if click else 0
        
        return {
            # 用户特征
            "user_id": user_id,
            "user_age": age,
            "user_gender": gender,
            "user_consumption": consumption,
            "user_history_items": history["item_ids"][:self.max_history_len],
            "user_history_actions": history["actions"][:self.max_history_len],
            
            # 商品特征
            "item_id": item_id,
            "category_id": category_id,
            "brand_id": brand_id,
            "price": price,
            
            # 场景
            "scene_id": self.scene_names.index(scene),
            "scene_name": scene,
            
            # 标签
            "ctr_label": click,
            "cvr_label": conversion,
            "gmv_label": gmv,
            "duration_label": duration,
            
            # 真实概率（用于评估）
            "ctr_prob": ctr,
            "cvr_prob": cvr
        }
    
    def generate_dataset(
        self,
        num_samples: int = 100000,
        scene_distribution: Optional[Dict[str, float]] = None
    ) -> List[Dict]:
        """
        生成完整数据集
        
        Args:
            num_samples: 样本数量
            scene_distribution: 场景分布（默认均衡）
        
        Returns:
            samples: 样本列表
        """
        if scene_distribution is None:
            scene_distribution = {"search": 0.35, "ad": 0.30, "recommend": 0.35}
        
        samples = []
        scenes = list(scene_distribution.keys())
        probs = list(scene_distribution.values())
        
        for _ in range(num_samples):
            scene = np.random.choice(scenes, p=probs)
            sample = self.generate_sample(scene=scene)
            samples.append(sample)
        
        return samples
    
    def generate_train_val_test(
        self,
        num_train: int = 800000,
        num_val: int = 100000,
        num_test: int = 100000
    ) -> Tuple[List[Dict], List[Dict], List[Dict]]:
        """生成训练、验证、测试集"""
        train_data = self.generate_dataset(num_train)
        val_data = self.generate_dataset(num_val)
        test_data = self.generate_dataset(num_test)
        
        return train_data, val_data, test_data


class MultiSceneDataset(Dataset):
    """
    多场景数据集
    
    PyTorch Dataset封装
    """
    
    def __init__(
        self,
        samples: List[Dict],
        max_history_len: int = 50
    ):
        """
        Args:
            samples: 样本列表
            max_history_len: 最大历史长度
        """
        self.samples = samples
        self.max_history_len = max_history_len
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict:
        sample = self.samples[idx]
        
        # 处理历史序列
        history_items = sample["user_history_items"]
        if len(history_items) < self.max_history_len:
            # 填充
            history_items = np.pad(
                history_items,
                (0, self.max_history_len - len(history_items)),
                constant_values=0
            )
        else:
            history_items = history_items[:self.max_history_len]
        
        return {
            # 用户特征
            "user_id": torch.tensor(sample["user_id"], dtype=torch.long),
            "user_age": torch.tensor(sample["user_age"], dtype=torch.float),
            "user_gender": torch.tensor(sample["user_gender"], dtype=torch.long),
            "user_consumption": torch.tensor(sample["user_consumption"], dtype=torch.float),
            "user_history_items": torch.tensor(history_items, dtype=torch.long),
            
            # 商品特征
            "item_id": torch.tensor(sample["item_id"], dtype=torch.long),
            "category_id": torch.tensor(sample["category_id"], dtype=torch.long),
            "brand_id": torch.tensor(sample["brand_id"], dtype=torch.long),
            "price": torch.tensor(np.log1p(sample["price"]), dtype=torch.float),
            
            # 场景
            "scene_id": torch.tensor(sample["scene_id"], dtype=torch.long),
            
            # 标签
            "ctr_label": torch.tensor(sample["ctr_label"], dtype=torch.float),
            "cvr_label": torch.tensor(sample["cvr_label"], dtype=torch.float),
            "gmv_label": torch.tensor(np.log1p(sample["gmv_label"]), dtype=torch.float),
            "duration_label": torch.tensor(np.log1p(sample["duration_label"]), dtype=torch.float)
        }


def create_dataloaders(
    train_data: List[Dict],
    val_data: List[Dict],
    test_data: List[Dict],
    batch_size: int = 8192,
    num_workers: int = 4
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """创建数据加载器"""
    train_dataset = MultiSceneDataset(train_data)
    val_dataset = MultiSceneDataset(val_data)
    test_dataset = MultiSceneDataset(test_data)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader
