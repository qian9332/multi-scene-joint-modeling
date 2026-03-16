# 多场景联合建模技术设计文档

## Technical Design Document for Multi-Scene Joint Modeling

---

## 1. 项目背景与目标

### 1.1 业务背景

在现代互联网平台中，搜索、广告、推荐是三大核心业务场景。传统做法是为每个场景独立建模，但这带来了以下问题：

1. **资源浪费**：每个场景独立模型导致参数量膨胀，GPU资源消耗大
2. **数据孤岛**：场景间数据无法共享，小场景样本不足
3. **迭代效率低**：多模型维护成本高，迭代周期长
4. **用户体验割裂**：场景间推荐逻辑不一致

### 1.2 项目目标

构建统一的多场景联合建模框架，实现：

| 目标 | 指标 | 目标值 |
|------|------|--------|
| 效果提升 | 搜索DCG@10 | +1.5% |
| | 推荐CVR | +5% |
| | 广告CPM | +3% |
| 效率提升 | 参数量 | 降低40% |
| | 训练时间 | 降低30% |
| | 推理延迟 | P99 < 50ms |
| 稳定性 | 跨场景GAP | < 0.5% |

---

## 2. 系统架构

### 2.1 整体架构

```
┌─────────────────────────────────────────────────────────────┐
│                    在线服务层 (Online Serving)                │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐  │
│  │ 动态路由器   │  │ 预测器      │  │ 缓存层              │  │
│  └─────────────┘  └─────────────┘  └─────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
                              │
┌─────────────────────────────────────────────────────────────┐
│                    模型层 (Model Layer)                      │
│  ┌─────────────────────────────────────────────────────┐   │
│  │              Meta-PLE 统一模型                        │   │
│  │  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌────────┐  │   │
│  │  │场景门控 │→ │共享专家 │→ │场景塔   │→ │任务塔  │  │   │
│  │  └─────────┘  └─────────┘  └─────────┘  └────────┘  │   │
│  └─────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
                              │
┌─────────────────────────────────────────────────────────────┐
│                    训练层 (Training Layer)                   │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐  │
│  │ 梯度投影    │  │ 多任务损失  │  │ 对比学习            │  │
│  └─────────────┘  └─────────────┘  └─────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
                              │
┌─────────────────────────────────────────────────────────────┐
│                    数据层 (Data Layer)                       │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐  │
│  │ 特征工程    │  │ 数据管道    │  │ 样本采样            │  │
│  └─────────────┘  └─────────────┘  └─────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

### 2.2 模型架构选择

根据任务耦合度选择合适的模型架构：

```
任务耦合度 > 0.7  →  Shared-Bottom
任务耦合度 0.4~0.7 →  MMoE
任务耦合度 < 0.4   →  PLE
多场景联合        →  Meta-PLE
```

---

## 3. 核心技术方案

### 3.1 场景门控网络

#### 3.1.1 设计动机

不同场景的用户意图分布差异大：
- 搜索：主动意图，意图强
- 广告：商业意图，意图中等
- 推荐：被动兴趣，意图弱

需要让模型自动学习场景权重，避免跷跷板效应。

#### 3.1.2 技术方案

```python
# 双层级门控设计
class SceneGateNetwork:
    # 第一层：场景感知门控
    scene_gate = GateNetwork(
        input_dim=scene_features,
        num_experts=num_scenes,
        kl_regularization=0.01  # 防止门控塌陷
    )
    
    # 第二层：专家内部特征域门控
    feature_gates = [
        GateNetwork(feature_input, num_feature_domains)
        for _ in range(num_scenes)
    ]
```

#### 3.1.3 关键设计点

1. **KL正则化**：防止门控塌陷到单一场景
2. **场景先验注入**：利用历史场景分布作为先验
3. **冷启动支持**：新场景固定权重走通用专家

### 3.2 梯度投影算法

#### 3.2.1 问题定义

多场景联合训练时，不同场景的梯度方向可能冲突：

```
搜索梯度 → 偏向NDCG
广告梯度 → 偏向eCPM
推荐梯度 → 偏向GMV/时长
```

直接加权求和会导致强场景主导，弱场景被"淹没"。

#### 3.2.2 解决方案

**Conflict-Proj算法**：

```python
# 1. 计算冲突矩阵
C_ij = g_i^T · g_j / (||g_i|| · ||g_j||)

# 2. 检测冲突
if min(C_ij) < threshold:
    # 3. 正交投影
    g_i^⊥ = g_i - Σ_{j≠i} β_ij · g_j

# 4. 冲突感知动量
μ = μ_0 · sigmoid(-γ · min(C_ij))
```

#### 3.2.3 效果验证

| 指标 | 基线 | 优化后 | 提升 |
|------|------|--------|------|
| 搜索NDCG@10 | 0.7234 | 0.7312 | +0.8% |
| 广告eCPM | ¥12.34 | ¥12.51 | +1.4% |
| 推荐GMV | ¥89.2万 | ¥90.2万 | +1.1% |

### 3.3 对比学习场景不变特征

#### 3.3.1 核心思想

提取场景不变表征Z，满足：
```
P(Y|Z) = P(Y|Z,S)
```
即给定表征Z，场景S与目标Y独立。

#### 3.3.2 SIR-CL框架

```python
# 三任务结构
class SIR_CL:
    # 主塔
    user_tower = Tower(output_dim=128)
    item_tower = Tower(output_dim=128)
    
    # 对比任务
    contrastive_loss = InfoNCE(
        temperature=0.07,
        queue_size=65536,
        momentum=0.995
    )
    
    # 场景对抗任务
    adversarial_loss = GradientReversal(
        discriminator=SceneDiscriminator(),
        lambda_schedule=cosine_ramp_up(0, 1)
    )
    
    # 业务任务
    ctr_loss = BinaryCrossEntropy()
```

#### 3.3.3 训练策略

```
总Loss = α·L_ctr + β·L_infoNCE + γ·L_adv
其中 α:β:γ = 1:0.5:0.3
```

### 3.4 动态推理路由

#### 3.4.1 设计动机

不同请求的复杂度差异大：
- 高置信度请求：可以用简单模型
- 低置信度请求：需要复杂模型

动态路由实现算力-效果帕累托最优。

#### 3.4.2 路由策略

```python
# 效用函数
U = α·SC - β·ΔL - γ·Cost

# 路由决策
if SC > 0.85 and ΔL < 5ms:
    model_tier = "large"   # 10层DCN + MMoE
elif SC > 0.6:
    model_tier = "medium"  # 4层DCN, INT8
else:
    model_tier = "small"   # 2层FM+LR, CPU
```

#### 3.4.3 效果

| 指标 | 基线 | 优化后 |
|------|------|--------|
| P99延迟 | 53ms | 35ms |
| 大模型调用率 | 100% | 45% |
| GMV | 基线 | +1.4% |

---

## 4. 数据方案

### 4.1 特征体系

#### 4.1.1 用户特征

| 特征名 | 类型 | 维度 | 说明 |
|--------|------|------|------|
| user_id | sparse | 64 | 用户ID嵌入 |
| user_age | dense | 1 | 年龄 |
| user_gender | sparse | 8 | 性别 |
| user_consumption | dense | 1 | 消费力 |
| user_history | sequence | 50×64 | 历史行为序列 |

#### 4.1.2 商品特征

| 特征名 | 类型 | 维度 | 说明 |
|--------|------|------|------|
| item_id | sparse | 64 | 商品ID嵌入 |
| category_id | sparse | 32 | 类目ID |
| brand_id | sparse | 32 | 品牌ID |
| price | dense | 1 | 价格(对数) |
| sales_count | dense | 1 | 销量(对数) |

#### 4.1.3 场景特征

| 特征名 | 类型 | 维度 | 说明 |
|--------|------|------|------|
| scene_id | sparse | 16 | 场景ID |
| position | dense | 1 | 展示位置 |
| hour | sparse | 24 | 小时 |
| day_of_week | sparse | 7 | 星期 |

### 4.2 样本采样策略

#### 4.2.1 场景平衡采样

```python
# 保证每个场景样本占比在合理范围
min_scene_ratio = 0.15
max_scene_ratio = 0.50

# 动态调整采样权重
scene_weights = {
    "search": 0.35,
    "ad": 0.30,
    "recommend": 0.35
}
```

#### 4.2.2 负采样

```python
# 正:负:hard = 1:4:16
negative_ratio = 4
hard_negative_ratio = 0.2

# Hard负例：过去7天未点击
hard_negatives = get_unclicked_items(user_id, days=7)
```

---

## 5. 训练方案

### 5.1 训练配置

```yaml
batch_size: 8192
num_epochs: 10
learning_rate: 0.001
optimizer: adamw
weight_decay: 0.01

# 学习率调度
scheduler: cosine_annealing_warm_restarts
warmup_steps: 2000

# 混合精度
mixed_precision: true

# 梯度累积
accumulation_steps: 4
```

### 5.2 损失函数

```python
# 多任务损失
L_total = α·L_ctr + β·L_cvr + γ·L_gmv + δ·L_duration

# 对比学习损失
L_total += λ_contrastive · L_infoNCE

# 场景先验损失
L_total += λ_prior · L_scene_prior

# 权重自动学习（不确定性加权）
weights = learnable_uncertainty_weights()
```

### 5.3 训练流程

```
1. 数据加载
   ├── 场景分层采样
   ├── 负采样
   └── 特征编码

2. 前向传播
   ├── 场景门控计算
   ├── 专家网络
   └── 任务塔

3. 损失计算
   ├── 多任务损失
   ├── 对比学习损失
   └── 场景先验损失

4. 梯度处理
   ├── 梯度投影
   ├── 梯度裁剪
   └── 梯度累积

5. 参数更新
   ├── 优化器步进
   └── 学习率调度
```

---

## 6. 评估方案

### 6.1 离线评估

| 指标 | 计算方式 | 目标 |
|------|----------|------|
| AUC | roc_auc_score | > 0.73 |
| LogLoss | binary_crossentropy | < 0.45 |
| GAUC | 按用户加权AUC | > 0.72 |
| ECE | Expected Calibration Error | < 0.03 |
| NDCG@10 | ndcg_score | > 0.65 |

### 6.2 在线A/B实验

#### 6.2.1 实验设计

```python
# 正交分层实验
Layer0: 基础流量层 (holdout 10%)
Layer1: 搜索实验层
Layer2: 广告实验层
Layer3: 推荐实验层

# 实验组配置
experiment_group = {
    "search": 5%,
    "ad": 5%,
    "recommend": 5%
}
```

#### 6.2.2 熔断机制

```python
# 触发条件
if CTR_drop > 2% or GMV_drop > 3%:
    trigger_rollback()

# 观察窗口
observation_window = 6 hours
```

### 6.3 负迁移检测

```python
# 双重差分
DID = (Y_treatment_after - Y_treatment_before) - 
      (Y_control_after - Y_control_before)

# 负迁移判定
if DID < -threshold and p_value < 0.05:
    alert_negative_transfer()
```

---

## 7. 工程实现

### 7.1 模型导出

```python
# TorchScript导出
traced_model = torch.jit.trace(model, example_input)
traced_model.save("model.pt")

# ONNX导出
torch.onnx.export(
    model,
    example_input,
    "model.onnx",
    opset_version=14
)

# TensorRT加速
trt_engine = tensorrt.Builder(logger).build_engine(
    onnx_file="model.onnx",
    config=config
)
```

### 7.2 量化

```python
# 动态量化
quantized_model = torch.quantization.quantize_dynamic(
    model,
    {nn.Linear},
    dtype=torch.qint8
)

# 静态量化
model.qconfig = torch.quantization.get_default_qconfig('fbgemm')
torch.quantization.prepare(model, inplace=True)
# 校准
calibrate(model, calibration_data)
torch.quantization.convert(model, inplace=True)
```

### 7.3 部署架构

```
┌─────────────────────────────────────────────────────────────┐
│                      Load Balancer                          │
└─────────────────────────────────────────────────────────────┘
                              │
        ┌─────────────────────┼─────────────────────┐
        │                     │                     │
┌───────┴───────┐     ┌───────┴───────┐     ┌───────┴───────┐
│  TF-Serving   │     │  TF-Serving   │     │  TF-Serving   │
│  (GPU)        │     │  (GPU)        │     │  (GPU)        │
│  User Tower   │     │  Item Tower   │     │  Full Model   │
└───────────────┘     └───────────────┘     └───────────────┘
        │                     │                     │
        └─────────────────────┼─────────────────────┘
                              │
┌─────────────────────────────────────────────────────────────┐
│                      Faiss Index                            │
│                   (GPU Vector Search)                       │
└─────────────────────────────────────────────────────────────┘
```

---

## 8. 风险与应对

### 8.1 技术风险

| 风险 | 影响 | 应对措施 |
|------|------|----------|
| 跷跷板效应 | 某场景效果下降 | 梯度投影、场景塔隔离 |
| 负迁移 | 旧场景效果下降 | 负迁移检测、动态权重 |
| 冷启动困难 | 新场景效果差 | 元学习、场景相似度 |
| 延迟超标 | 线上不可用 | 动态路由、模型量化 |

### 8.2 业务风险

| 风险 | 影响 | 应对措施 |
|------|------|----------|
| 数据泄露 | 合规问题 | 特征隔离、联邦学习 |
| 灰度失败 | 业务损失 | 熔断机制、快速回滚 |
| 指标冲突 | 目标不一致 | 多目标优化、帕累托前沿 |

---

## 9. 时间规划

| 阶段 | 内容 | 时间 |
|------|------|------|
| Phase 1 | 数据准备、特征工程 | 2周 |
| Phase 2 | 模型开发、离线验证 | 3周 |
| Phase 3 | 在线A/B实验 | 2周 |
| Phase 4 | 全量上线、监控 | 1周 |

---

## 10. 参考资料

1. Ma J, et al. "Modeling Task Relationships in Multi-task Learning with Multi-gate Mixture-of-Experts" KDD 2018
2. Tang H, et al. "Progressive Layered Extraction (PLE): A Novel Multi-Task Learning (MTL) Model for Personalized Recommendations" RecSys 2020
3. Yu T, et al. "Gradient Surgery for Multi-Task Learning" NeurIPS 2020
4. Chen Z, et al. "GradNorm: Gradient Normalization for Adaptive Loss Balancing in Deep Multitask Networks" ICML 2018
