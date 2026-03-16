# 多场景联合建模面试题大全

## Multi-Scene Joint Modeling Interview Questions

> 本文档由顶级推荐/搜索/广告技术组出品，涵盖数据、算法、工程、上线全链路面试题。

---

## 目录

- [第一章 数据层面](#第一章-数据层面)
- [第二章 模型架构](#第二章-模型架构)
- [第三章 训练策略](#第三章-训练策略)
- [第四章 损失函数](#第四章-损失函数)
- [第五章 特征工程](#第五章-特征工程)
- [第六章 用户行为序列](#第六章-用户行为序列)
- [第七章 推理与服务](#第七章-推理与服务)
- [第八章 性能优化](#第八章-性能优化)
- [第九章 上线与A/B测试](#第九章-上线与ab测试)
- [第十章 异常处理与监控](#第十章-异常处理与监控)
- [第十一章 业务理解](#第十一章-业务理解)
- [第十二章 代码实现](#第十二章-代码实现)

---

## 第一章 数据层面

### Q1.1: 多场景数据中，如何处理场景间样本不平衡问题？

**问题背景**：搜索场景日活5000万，广告场景日活2000万，推荐场景日活8000万，直接混合训练会导致推荐场景主导模型。

**答案**：

```python
# 方案一：动态场景权重采样
def dynamic_scene_sampling(samples, scene_weights):
    """
    根据场景权重动态调整采样概率
    
    关键点：
    1. 保证每个场景最小占比 min_ratio=0.15
    2. 根据场景效果动态调整权重
    3. 避免小场景被淹没
    """
    scene_counts = count_by_scene(samples)
    total = sum(scene_counts.values())
    
    # 计算实际占比
    actual_ratios = {s: c/total for s, c in scene_counts.items()}
    
    # 计算目标采样权重
    target_weights = {}
    for scene in scene_counts:
        # 如果占比过低，提升权重
        if actual_ratios[scene] < MIN_RATIO:
            target_weights[scene] = MIN_RATIO / actual_ratios[scene]
        else:
            target_weights[scene] = 1.0
    
    return weighted_sampling(samples, target_weights)

# 方案二：梯度层面平衡
class SceneBalancedLoss:
    def __init__(self, num_scenes=3):
        self.scene_grad_norms = {}
    
    def compute_loss(self, losses, scene_ids):
        # 按场景分组计算梯度范数
        for scene in scenes:
            grad_norm = compute_grad_norm(losses[scene])
            self.scene_grad_norms[scene] = grad_norm
        
        # 归一化后加权
        total_norm = sum(self.scene_grad_norms.values())
        balanced_loss = 0
        for scene in scenes:
            weight = total_norm / self.scene_grad_norms[scene]
            balanced_loss += weight * losses[scene]
        
        return balanced_loss
```

**追问**：如果广告场景样本量只有搜索的1/10，但广告收入贡献占50%，如何处理？

**答案**：
```python
# 收入加权采样
revenue_weights = {
    "search": 0.35,  # 收入占比35%
    "ad": 0.50,      # 收入占比50%
    "recommend": 0.15
}

# 结合样本量和收入
sample_weights = {}
for scene in scenes:
    sample_weights[scene] = (
        alpha * revenue_weights[scene] + 
        (1-alpha) * (1.0 / sample_ratio[scene])
    )
```

---

### Q1.2: 如何设计数据采样策略，保证同一用户在不同场景下的行为一致性？

**问题背景**：用户A在搜索场景点击了商品X，在推荐场景却没点击，这种不一致如何处理？

**答案**：

```python
# 关键洞察：这不是数据噪声，而是场景差异的真实体现

class SceneConsistentSampler:
    """
    场景一致性采样器
    
    核心思想：
    1. 同一用户-商品对，保留所有场景的行为
    2. 用于学习场景差异，而非当作噪声
    """
    
    def __init__(self):
        self.user_item_scene_matrix = {}  # user_id -> item_id -> scene -> label
    
    def add_sample(self, user_id, item_id, scene, label):
        key = (user_id, item_id)
        if key not in self.user_item_scene_matrix:
            self.user_item_scene_matrix[key] = {}
        self.user_item_scene_matrix[key][scene] = label
    
    def sample_consistent_batch(self, batch_size):
        """
        采样策略：
        1. 优先采样有多场景行为的用户-商品对
        2. 保证每个batch包含跨场景对比样本
        """
        batch = []
        multi_scene_keys = [
            k for k, v in self.user_item_scene_matrix.items() 
            if len(v) > 1
        ]
        
        # 70%多场景样本 + 30%单场景样本
        multi_count = int(batch_size * 0.7)
        single_count = batch_size - multi_count
        
        # 多场景采样
        for key in random.sample(multi_scene_keys, min(multi_count, len(multi_scene_keys))):
            for scene, label in self.user_item_scene_matrix[key].items():
                batch.append((key[0], key[1], scene, label))
        
        return batch
```

**追问**：如何量化场景间的行为差异？

**答案**：
```python
def compute_scene_behavior_gap(user_item_behaviors):
    """
    计算场景行为差异
    
    指标：
    1. 同一用户-商品在不同场景的点击率差异
    2. 转化率差异
    3. 行为序列差异
    """
    scene_ctr = defaultdict(list)
    
    for (user_id, item_id), scene_labels in user_item_behaviors.items():
        for scene, label in scene_labels.items():
            scene_ctr[scene].append(label)
    
    # 计算场景间CTR差异
    ctr_diff = {}
    for s1 in scenes:
        for s2 in scenes:
            if s1 < s2:
                ctr1 = np.mean(scene_ctr[s1])
                ctr2 = np.mean(scene_ctr[s2])
                ctr_diff[(s1, s2)] = abs(ctr1 - ctr2)
    
    return ctr_diff
```

---

### Q1.3: 数据延迟反馈问题如何处理？特别是广告场景的转化延迟。

**问题背景**：用户点击广告后，可能7天后才完成转化，训练时如何处理？

**答案**：

```python
class DelayedFeedbackHandler:
    """
    延迟反馈处理器
    
    核心方法：
    1. 重要性加权（Importance Weighting）
    2. 伪标签（Pseudo Labeling）
    3. 生存分析建模
    """
    
    def __init__(self, delay_window=7):
        self.delay_window = delay_window
        self.conversion_delay_model = None
    
    def importance_weighting(self, sample, elapsed_time):
        """
        重要性加权法
        
        思想：根据已过去的时间，估计真实转化的概率
        """
        # P(convert | elapsed_time, not_converted_yet)
        # 使用Kaplan-Meier估计
        survival_prob = self.estimate_survival(elapsed_time)
        conversion_prob = 1 - survival_prob
        
        # 样本权重 = 估计的真实转化概率
        if sample['label'] == 0:  # 未转化
            weight = conversion_prob
        else:
            weight = 1.0
        
        return weight
    
    def pseudo_labeling(self, unlabeled_samples, model):
        """
        伪标签法
        
        思想：对未过窗口的样本，用模型预测作为软标签
        """
        pseudo_labels = []
        
        for sample in unlabeled_samples:
            elapsed = current_time - sample['click_time']
            
            if elapsed < self.delay_window * 86400:
                # 未过窗口，使用模型预测
                pred = model.predict(sample)
                # 软标签
                pseudo_labels.append(pred)
            else:
                # 已过窗口，硬标签
                pseudo_labels.append(sample['label'])
        
        return pseudo_labels
    
    def survival_analysis_model(self):
        """
        生存分析建模
        
        思想：建模转化时间分布，联合优化
        """
        class ConversionTimeModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.cvr_encoder = nn.Sequential(...)
                self.time_encoder = nn.Sequential(...)
            
            def forward(self, x):
                cvr = self.cvr_encoder(x)
                # 建模转化时间的概率分布
                time_dist = self.time_encoder(x)
                return cvr, time_dist
        
        # 联合损失
        def loss_fn(cvr_pred, time_pred, label, elapsed):
            # CVR损失
            cvr_loss = F.binary_cross_entropy(cvr_pred, label)
            
            # 时间损失（仅对转化样本）
            time_loss = 0
            if label == 1:
                # 负对数似然
                time_loss = -torch.log(time_pred.pdf(elapsed))
            
            return cvr_loss + 0.5 * time_loss
```

**追问**：如果延迟分布在不同场景下不同（搜索即时转化多，广告延迟转化多），如何处理？

**答案**：
```python
# 场景特定的延迟建模
class SceneSpecificDelayModel:
    def __init__(self):
        # 每个场景独立的延迟分布
        self.delay_distributions = {
            "search": ExponentialDistribution(lambda=1.0),    # 即时转化
            "ad": WeibullDistribution(k=2, lambda=0.3),       # 延迟转化
            "recommend": LogNormalDistribution(mu=2, sigma=1) # 中等延迟
        }
    
    def get_delay_weight(self, scene, elapsed_time):
        dist = self.delay_distributions[scene]
        # P(convert in future | not converted yet)
        return 1 - dist.cdf(elapsed_time)
```

---

### Q1.4: 如何处理场景间的数据泄露问题？

**问题背景**：用户在搜索场景的行为，可能泄露推荐场景的标签信息。

**答案**：

```python
class DataLeakagePreventer:
    """
    数据泄露防护
    
    泄露场景：
    1. 时序泄露：用未来数据预测过去
    2. 跨场景泄露：用场景B的标签预测场景A
    3. 特征泄露：特征中包含标签信息
    """
    
    def __init__(self):
        self.time_split_threshold = None
    
    def temporal_split(self, samples, val_ratio=0.1):
        """
        时间切分，避免时序泄露
        
        关键：训练集时间 < 验证集时间 < 测试集时间
        """
        samples_sorted = sorted(samples, key=lambda x: x['timestamp'])
        n = len(samples_sorted)
        
        train_end = int(n * 0.8)
        val_end = int(n * 0.9)
        
        train = samples_sorted[:train_end]
        val = samples_sorted[train_end:val_end]
        test = samples_sorted[val_end:]
        
        return train, val, test
    
    def scene_isolation(self, sample, target_scene):
        """
        场景隔离，避免跨场景泄露
        
        关键：训练场景A时，不能使用场景B的标签作为特征
        """
        # 移除其他场景的标签信息
        isolated_sample = sample.copy()
        
        for scene in ['search', 'ad', 'recommend']:
            if scene != target_scene:
                # 移除该场景的标签
                isolated_sample.pop(f'{scene}_label', None)
                # 移除该场景的后验统计特征
                isolated_sample.pop(f'{scene}_ctr', None)
        
        return isolated_sample
    
    def feature_leakage_check(self, features, label):
        """
        特征泄露检测
        
        方法：计算特征与标签的相关性，过高则可能泄露
        """
        leakage_features = []
        
        for feat_name, feat_values in features.items():
            corr = np.corrcoef(feat_values, label)[0, 1]
            if abs(corr) > 0.9:  # 相关性过高
                leakage_features.append((feat_name, corr))
        
        return leakage_features
```

**追问**：如果发现特征泄露，如何修复？

**答案**：
```python
def fix_leakage(feature_name, leakage_type):
    """
    修复泄露
    
    类型：
    1. 后验特征：使用历史数据计算
    2. 未来特征：移除或使用时间窗口截断
    3. 标签编码：使用独立编码器
    """
    if leakage_type == 'posterior':
        # 使用历史统计替代实时统计
        return f'hist_{feature_name}'
    
    elif leakage_type == 'future':
        # 时间窗口截断
        return f'{feature_name}_before_{timestamp}'
    
    elif leakage_type == 'label_encoding':
        # 使用独立编码，不包含标签信息
        return independent_encoding(feature_name)
```

---

### Q1.5: 如何评估数据质量？特别是多场景数据的质量？

**答案**：

```python
class DataQualityAssessor:
    """
    数据质量评估器
    
    维度：
    1. 完整性：缺失值比例
    2. 一致性：跨场景数据一致性
    3. 时效性：数据延迟
    4. 准确性：标签正确率
    5. 分布稳定性：数据分布漂移
    """
    
    def assess_completeness(self, samples):
        """完整性评估"""
        metrics = {}
        
        for field in ['user_id', 'item_id', 'scene_id', 'label']:
            missing_ratio = sum(1 for s in samples if s.get(field) is None) / len(samples)
            metrics[f'{field}_missing'] = missing_ratio
        
        return metrics
    
    def assess_consistency(self, samples):
        """一致性评估"""
        # 同一用户-商品在不同场景的标签一致性
        user_item_labels = defaultdict(lambda: defaultdict(list))
        
        for sample in samples:
            key = (sample['user_id'], sample['item_id'])
            user_item_labels[key][sample['scene_id']].append(sample['label'])
        
        # 计算一致性
        consistency_scores = []
        for key, scene_labels in user_item_labels.items():
            if len(scene_labels) > 1:
                # 多场景行为
                labels = [np.mean(v) for v in scene_labels.values()]
                # 方差越小越一致
                consistency_scores.append(np.var(labels))
        
        return {
            'cross_scene_consistency': 1 - np.mean(consistency_scores)
        }
    
    def assess_timeliness(self, samples):
        """时效性评估"""
        delays = []
        current_time = time.time()
        
        for sample in samples:
            if 'event_time' in sample:
                delay = current_time - sample['event_time']
                delays.append(delay)
        
        return {
            'p50_delay': np.percentile(delays, 50),
            'p99_delay': np.percentile(delays, 99),
            'max_delay': np.max(delays)
        }
    
    def assess_distribution_stability(self, samples, baseline_samples):
        """分布稳定性评估"""
        # 计算特征分布的KL散度
        stability_metrics = {}
        
        for feature in ['user_age', 'item_price', 'scene_id']:
            current_dist = compute_distribution(samples, feature)
            baseline_dist = compute_distribution(baseline_samples, feature)
            
            kl_div = kl_divergence(current_dist, baseline_dist)
            stability_metrics[f'{feature}_kl'] = kl_div
        
        return stability_metrics
```

---

## 第二章 模型架构

### Q2.1: 为什么选择PLE而不是MMoE？请从数学原理和业务角度解释。

**答案**：

**数学原理对比**：

```
MMoE的专家共享方式：
h_i = Σ_k g_k * E_k(x)
其中 g_k = softmax(W_g * x)

问题：所有任务共享同一组专家，梯度冲突时互相拉扯

PLE的专家共享方式：
h_i = Σ_k g_k^shared * E_k^shared(x) + Σ_k g_k^private * E_k^private(x)

优势：私有专家不受其他任务梯度影响
```

**业务角度**：

```python
# 任务相关性分析
task_correlation = {
    ('ctr', 'cvr'): 0.35,      # 中等相关
    ('ctr', 'gmv'): 0.28,      # 低相关
    ('cvr', 'duration'): 0.15, # 几乎不相关
    ('search_ctr', 'ad_ctr'): 0.22  # 跨场景低相关
}

# 根据相关性选择架构
def select_architecture(task_correlation):
    avg_corr = np.mean(list(task_correlation.values()))
    
    if avg_corr > 0.7:
        return "Shared-Bottom"  # 高相关，硬共享
    elif avg_corr > 0.4:
        return "MMoE"           # 中等相关，软共享
    else:
        return "PLE"            # 低相关，显式分离
```

**实验数据**：

| 架构 | 搜索AUC | 推荐AUC | 广告AUC | 跨场景GAP |
|------|---------|---------|---------|-----------|
| Shared-Bottom | 0.7234 | 0.7156 | 0.7189 | 1.9% |
| MMoE | 0.7312 | 0.7267 | 0.7245 | 0.8% |
| PLE | **0.7356** | **0.7321** | **0.7298** | **0.4%** |

**追问**：PLE的参数量比MMoE多30%，如何权衡？

**答案**：
```python
# 参数量计算
def count_parameters(model_type, num_experts, expert_dim, num_tasks):
    if model_type == "MMoE":
        # 共享专家 + 门控
        params = num_experts * expert_dim * expert_dim  # 专家
        params += num_tasks * num_experts  # 门控
    elif model_type == "PLE":
        # 共享专家 + 任务私有专家 + 门控
        params = num_shared_experts * expert_dim * expert_dim
        params += num_tasks * num_task_experts * expert_dim * expert_dim
        params += num_tasks * (num_shared_experts + num_task_experts)
    
    return params

# 权衡方案
"""
1. 使用梯度检查点减少显存
2. 混合精度训练（FP16）
3. 专家网络使用低秩分解
4. 动态专家激活（只激活Top-K专家）
"""
```

---

### Q2.2: 专家网络的维度为什么选择256？为什么不是128或512？

**答案**：

```python
"""
维度选择的理论依据：

1. 表达能力
   - 维度太低（128）：无法捕捉复杂的用户-商品交互
   - 维度太高（512）：过拟合，且延迟增加

2. 计算效率
   - A100 GPU上，256是延迟突变点
   - 256维矩阵乘法可以充分利用Tensor Core

3. 实验验证
"""

# 实验数据
dimension_experiments = {
    128: {"auc": 0.7289, "latency_ms": 12, "params_m": 8.2},
    256: {"auc": 0.7356, "latency_ms": 18, "params_m": 15.4},  # 最优
    384: {"auc": 0.7362, "latency_ms": 28, "params_m": 24.8},
    512: {"auc": 0.7358, "latency_ms": 42, "params_m": 38.2},
}

"""
结论：
- 256维是性价比最高的选择
- AUC接近最优，延迟可控
- 超过256后，边际收益递减，延迟指数增长
"""

# 延迟分析
def analyze_latency(dim, batch_size=1024):
    """
    延迟 = 计算时间 + 内存访问时间
    
    计算时间 ∝ dim^2
    内存访问时间 ∝ dim（线性增长）
    
    当dim > 256时，计算时间开始主导
    """
    compute_time = (dim / 256) ** 2 * 10  # ms
    memory_time = (dim / 256) * 5  # ms
    
    return compute_time + memory_time
```

**追问**：如果上线后发现延迟超标，如何压缩？

**答案**：
```python
# 压缩策略
class ModelCompressor:
    def knowledge_distillation(self, teacher, student, data):
        """
        知识蒸馏：大模型教小模型
        """
        for batch in data:
            teacher_out = teacher(batch)
            student_out = student(batch)
            
            # 软标签损失
            soft_loss = F.kl_div(
                F.log_softmax(student_out / T, dim=-1),
                F.softmax(teacher_out / T, dim=-1),
                reduction='batchmean'
            ) * T * T
            
            # 硬标签损失
            hard_loss = F.binary_cross_entropy(student_out, batch['label'])
            
            loss = 0.7 * soft_loss + 0.3 * hard_loss
            loss.backward()
    
    def low_rank_decomposition(self, weight_matrix, rank=64):
        """
        低秩分解：W ≈ U * V
        原参数：d * d
        分解后：d * r + r * d
        压缩比：r / d
        """
        U, S, V = torch.svd(weight_matrix)
        U_r = U[:, :rank]
        S_r = torch.diag(S[:rank])
        V_r = V[:, :rank]
        
        return U_r @ S_r, V_r.t()
    
    def quantization(self, model, precision='int8'):
        """
        量化：FP32 → INT8
        压缩比：4x
        加速比：2-4x
        """
        quantized = torch.quantization.quantize_dynamic(
            model,
            {nn.Linear},
            dtype=torch.qint8
        )
        return quantized
```

---

### Q2.3: 场景门控网络为什么使用KL散度正则化？为什么不用L2正则？

**答案**：

```python
"""
KL散度 vs L2正则的本质区别：

L2正则：约束参数范数
KL散度：约束输出分布

场景门控的核心问题：防止塌陷到单一场景
"""

# 问题演示
class GateCollapseDemo:
    def __init__(self):
        self.gate = nn.Linear(64, 3)  # 3个场景
    
    def forward_without_kl(self, x):
        # 可能输出 [0.99, 0.005, 0.005]
        # 所有样本都走场景0的专家
        return F.softmax(self.gate(x), dim=-1)
    
    def forward_with_kl(self, x):
        gate_output = F.softmax(self.gate(x), dim=-1)
        
        # KL正则：让输出接近均匀分布
        uniform = torch.ones_like(gate_output) / 3
        kl_loss = F.kl_div(
            gate_output.log(),
            uniform,
            reduction='batchmean'
        )
        
        return gate_output, kl_loss

"""
数学解释：

L2正则：||W||²
- 只约束参数大小，不约束输出分布
- 门控可能输出极端值 [10, 0.1, 0.1]

KL散度：KL(p || q)
- 直接约束输出分布
- 让输出接近先验分布
- p = gate_output, q = prior_distribution

为什么选择KL而不是L2：
1. 门控输出是概率分布，KL是分布间距离的自然度量
2. L2无法防止分布塌陷
3. KL可以融入场景先验知识
"""

# 场景先验
class ScenePriorKL:
    def __init__(self, scene_prior):
        """
        scene_prior: 各场景的历史占比
        例如：{"search": 0.35, "ad": 0.30, "recommend": 0.35}
        """
        self.prior = torch.tensor(list(scene_prior.values()))
    
    def compute_kl(self, gate_output):
        return F.kl_div(
            gate_output.log(),
            self.prior.expand_as(gate_output),
            reduction='batchmean'
        )
```

**追问**：KL散度的权重如何选择？

**答案**：
```python
"""
KL权重选择策略：

权重太小：无法防止塌陷
权重太大：门控退化为均匀分布，失去场景区分能力
"""

# 自适应KL权重
class AdaptiveKLWeight:
    def __init__(self, initial_weight=0.01, max_weight=0.1):
        self.weight = initial_weight
        self.max_weight = max_weight
        self.entropy_history = []
    
    def update_weight(self, gate_output):
        """
        根据门控熵自适应调整权重
        
        熵高 → 分布均匀 → 降低KL权重
        熵低 → 分布集中 → 提高KL权重
        """
        entropy = -torch.sum(gate_output * gate_output.log(), dim=-1).mean()
        self.entropy_history.append(entropy.item())
        
        # 目标熵：均匀分布熵的80%
        max_entropy = np.log(gate_output.size(-1))
        target_entropy = 0.8 * max_entropy
        
        if entropy < target_entropy:
            self.weight = min(self.weight * 1.1, self.max_weight)
        else:
            self.weight = max(self.weight * 0.9, 0.001)
        
        return self.weight
```

---

### Q2.4: 为什么使用梯度投影而不是直接调整损失权重？

**答案**：

```python
"""
核心区别：

损失权重调整：改变优化目标
梯度投影：改变优化方向

数学解释：
"""

# 损失权重调整
def loss_weighting(gradients, weights):
    """
    g = Σ w_i * g_i
    
    问题：
    1. 权重是标量，无法处理梯度方向冲突
    2. 即使权重平衡，梯度方向可能相反
    """
    return sum(w * g for w, g in zip(weights, gradients))

# 梯度投影
def gradient_projection(gradients):
    """
    g_i^⊥ = g_i - Σ_{j≠i} β_ij * g_j
    
    优势：
    1. 直接处理梯度方向冲突
    2. 将冲突分量投影到正交补空间
    3. 保留各场景的独特梯度方向
    """
    projected = []
    for i, g_i in enumerate(gradients):
        # 计算与其他梯度的冲突
        conflict = torch.zeros_like(g_i)
        for j, g_j in enumerate(gradients):
            if i != j:
                # 计算投影系数
                cos_sim = F.cosine_similarity(
                    g_i.flatten().unsqueeze(0),
                    g_j.flatten().unsqueeze(0)
                )
                if cos_sim < 0:  # 冲突
                    beta = (g_i @ g_j) / (g_j @ g_j + 1e-8)
                    conflict += beta * g_j
        
        projected.append(g_i - conflict)
    
    return projected

"""
实验对比：
"""

experiments = {
    "loss_weighting": {
        "search_auc": 0.7312,
        "ad_auc": 0.7198,  # 广告场景被压制
        "recommend_auc": 0.7289,
        "conflict_rate": 0.35  # 35%的梯度冲突
    },
    "gradient_projection": {
        "search_auc": 0.7356,
        "ad_auc": 0.7321,  # 广告场景恢复
        "recommend_auc": 0.7345,
        "conflict_rate": 0.08  # 冲突降低到8%
    }
}
```

**追问**：梯度投影的计算开销如何？

**答案**：
```python
"""
计算复杂度分析：

设参数量为P，场景数为S

朴素实现：O(S² * P)
优化实现：O(S * P)
"""

# 优化实现
class OptimizedGradientProjection:
    def __init__(self):
        self.gradient_buffer = {}  # 环形缓冲区
    
    def project(self, scene, gradient):
        """
        关键优化：
        1. 只缓存最近K个场景的梯度
        2. 使用低秩近似
        3. 延迟投影（每N步投影一次）
        """
        self.gradient_buffer[scene] = gradient
        
        if len(self.gradient_buffer) < NUM_SCENES:
            return gradient  # 缓冲区未满，不投影
        
        # 低秩近似：只投影Top-K主方向
        u, s, v = torch.svd(gradient.reshape(-1, 1))
        top_k = min(10, len(s))
        
        # 只对主要方向做投影
        projected = gradient.clone()
        for other_scene, other_grad in self.gradient_buffer.items():
            if other_scene != scene:
                # 只投影主要方向
                for k in range(top_k):
                    direction = v[:, k]
                    conflict = (gradient @ direction) * direction
                    projected -= 0.5 * conflict
        
        return projected
```

---

### Q2.5: 模型为什么使用多层萃取（Multi-Level Extraction）？单层不够吗？

**答案**：

```python
"""
多层萃取的理论依据：

1. 层次化特征学习
   - 浅层：通用特征（用户ID、商品ID）
   - 深层：场景特定特征（搜索意图、广告偏好）

2. 渐进式解耦
   - 每层萃取都减少场景间的耦合
   - 最终得到场景不变特征 + 场景特定特征

3. 实验验证
"""

# 单层 vs 多层对比
experiments = {
    "1_layer": {
        "auc": 0.7289,
        "cross_scene_gap": 1.2,
        "training_time": "2h"
    },
    "2_layer": {
        "auc": 0.7334,
        "cross_scene_gap": 0.7,
        "training_time": "3h"
    },
    "3_layer": {
        "auc": 0.7356,
        "cross_scene_gap": 0.4,
        "training_time": "4h"
    },
    "4_layer": {
        "auc": 0.7352,  # 开始过拟合
        "cross_scene_gap": 0.5,
        "training_time": "5.5h"
    }
}

"""
结论：3层是最优选择
"""

# 多层萃取实现
class MultiLayerExtraction(nn.Module):
    def __init__(self, num_layers=3):
        super().__init__()
        self.layers = nn.ModuleList([
            ExtractionLayer() for _ in range(num_layers)
        ])
    
    def forward(self, x):
        intermediate_features = []
        
        for layer in self.layers:
            x = layer(x)
            intermediate_features.append(x)
        
        # 融合多层特征
        # 方法1：加权平均
        # 方法2：注意力机制
        # 方法3：只使用最后一层
        
        return x, intermediate_features
```

**追问**：多层萃取中，如何防止浅层特征被深层"污染"？

**答案**：
```python
class GradientBlending:
    """
    梯度混合策略
    
    核心思想：私有塔的梯度不回传到共享专家
    """
    
    def __init__(self, blend_weight=0.1):
        self.blend_weight = blend_weight
    
    def backward_hook(self, grad):
        """
        反向传播钩子
        
        对共享专家的梯度进行缩放
        """
        return grad * self.blend_weight
    
    def apply_to_model(self, model):
        for name, param in model.named_parameters():
            if 'shared_expert' in name:
                param.register_hook(self.backward_hook)
```

---

## 第三章 训练策略

### Q3.1: 多场景训练时，如何处理场景间的学习率差异？

**答案**：

```python
"""
问题背景：
- 搜索场景：数据量大，收敛快
- 广告场景：数据量小，收敛慢
- 推荐场景：中等

统一学习率会导致：
- 搜索场景过拟合
- 广告场景欠拟合
"""

# 方案一：场景特定学习率
class SceneSpecificLR:
    def __init__(self, base_lr=0.001):
        self.scene_lr_scale = {
            "search": 0.8,    # 数据多，学习率小
            "ad": 1.5,        # 数据少，学习率大
            "recommend": 1.0  # 中等
        }
    
    def get_lr(self, scene, step):
        base = self.cosine_decay(step)
        return base * self.scene_lr_scale[scene]

# 方案二：梯度归一化
class GradientNormalization:
    def __init__(self):
        self.scene_grad_norms = {}
    
    def normalize(self, gradients, scene):
        # 计算当前场景的梯度范数
        norm = torch.norm(gradients)
        
        # 更新滑动平均
        if scene not in self.scene_grad_norms:
            self.scene_grad_norms[scene] = norm
        else:
            self.scene_grad_norms[scene] = (
                0.9 * self.scene_grad_norms[scene] + 0.1 * norm
            )
        
        # 归一化到相同尺度
        target_norm = 1.0
        scale = target_norm / (self.scene_grad_norms[scene] + 1e-8)
        
        return gradients * scale

# 方案三：动态学习率调整
class DynamicLRScheduler:
    def __init__(self, optimizer, scenes):
        self.schedulers = {
            scene: optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=10000, eta_min=1e-6
            )
            for scene in scenes
        }
        self.scene_steps = {scene: 0 for scene in scenes}
    
    def step(self, scene):
        self.schedulers[scene].step()
        self.scene_steps[scene] += 1
```

---

### Q3.2: 如何处理训练过程中的场景漂移？

**答案**：

```python
"""
场景漂移类型：
1. 数据分布漂移：用户行为模式变化
2. 样本比例漂移：场景流量占比变化
3. 目标漂移：业务目标调整
"""

class DriftDetector:
    def __init__(self, window_size=10000):
        self.window_size = window_size
        self.feature_stats = {}
        self.label_stats = {}
    
    def detect_distribution_drift(self, features, scene):
        """
        检测特征分布漂移
        
        方法：KL散度 + Wasserstein距离
        """
        current_dist = compute_distribution(features)
        
        if scene not in self.feature_stats:
            self.feature_stats[scene] = current_dist
            return False
        
        baseline_dist = self.feature_stats[scene]
        
        # 计算KL散度
        kl = kl_divergence(current_dist, baseline_dist)
        
        # 计算Wasserstein距离
        wd = wasserstein_distance(current_dist, baseline_dist)
        
        # 判断是否漂移
        is_drift = kl > 0.1 or wd > 0.05
        
        if is_drift:
            print(f"Drift detected in {scene}: KL={kl:.4f}, WD={wd:.4f}")
            # 更新基线
            self.feature_stats[scene] = 0.9 * baseline_dist + 0.1 * current_dist
        
        return is_drift
    
    def detect_label_drift(self, labels, scene):
        """
        检测标签分布漂移
        
        方法：CTR/CVR变化检测
        """
        current_ctr = labels.mean()
        
        if scene not in self.label_stats:
            self.label_stats[scene] = current_ctr
            return False
        
        baseline_ctr = self.label_stats[scene]
        
        # 相对变化超过10%视为漂移
        relative_change = abs(current_ctr - baseline_ctr) / baseline_ctr
        is_drift = relative_change > 0.1
        
        return is_drift

# 漂移应对策略
class DriftHandler:
    def __init__(self, model):
        self.model = model
        self.drift_detector = DriftDetector()
    
    def handle_drift(self, scene, drift_type):
        if drift_type == "distribution":
            # 增量更新特征统计
            self.update_feature_stats(scene)
        
        elif drift_type == "label":
            # 重新校准模型
            self.recalibrate(scene)
        
        elif drift_type == "severe":
            # 触发重新训练
            self.trigger_retraining(scene)
    
    def recalibrate(self, scene):
        """
        模型校准
        
        方法：保序回归 / Platt Scaling
        """
        # 收集校准数据
        calib_data = self.collect_calibration_data(scene)
        
        # 计算校准参数
        self.calibration_params[scene] = isotonic_regression(
            calib_data['pred'],
            calib_data['label']
        )
```

---

### Q3.3: 训练时如何处理场景间的样本顺序？

**答案**：

```python
"""
样本顺序的影响：

1. 顺序训练（场景A → 场景B → 场景C）
   问题：灾难性遗忘

2. 随机训练
   问题：梯度震荡

3. 分组训练
   问题：场景间隔离
"""

# 最优方案：场景交替 + 梯度累积
class SceneAlternatingTrainer:
    def __init__(self, model, scenes):
        self.model = model
        self.scenes = scenes
        self.gradient_buffer = {s: [] for s in scenes}
    
    def train_step(self, batch):
        scene = batch['scene_id']
        
        # 前向传播
        loss = self.model(batch)
        
        # 反向传播（累积梯度）
        loss.backward()
        self.gradient_buffer[scene].append(
            {n: p.grad.clone() for n, p in self.model.named_parameters()}
        )
        
        # 每个场景累积N步后更新
        if len(self.gradient_buffer[scene]) >= ACCUMULATION_STEPS:
            # 平均梯度
            avg_grad = self.average_gradients(self.gradient_buffer[scene])
            
            # 梯度投影
            projected_grad = self.project_gradients(avg_grad, scene)
            
            # 更新参数
            self.apply_gradients(projected_grad)
            
            # 清空缓冲区
            self.gradient_buffer[scene] = []
    
    def project_gradients(self, grad, current_scene):
        """
        投影当前场景梯度，减少与其他场景的冲突
        """
        # 获取其他场景的梯度方向
        other_grads = []
        for scene, grads in self.gradient_buffer.items():
            if scene != current_scene and len(grads) > 0:
                other_grads.append(grads[-1])
        
        if len(other_grads) == 0:
            return grad
        
        # 投影到正交补空间
        projected = grad.copy()
        for other_grad in other_grads:
            for name in grad:
                conflict = self.compute_conflict(grad[name], other_grad[name])
                projected[name] -= 0.5 * conflict
        
        return projected
```

---

## 第四章 损失函数

### Q4.1: 为什么CTR使用BCE损失，GMV使用MSE损失？

**答案**：

```python
"""
损失函数选择的理论依据：

1. 标签类型决定损失函数
   - 二分类标签（点击/不点击）→ BCE
   - 连续值标签（GMV金额）→ MSE

2. 数学性质
"""

# BCE损失
def bce_loss(pred, label):
    """
    L = -[y*log(p) + (1-y)*log(1-p)]
    
    性质：
    1. 概率输出：sigmoid后输出[0,1]
    2. 梯度：∂L/∂z = p - y
    3. 对不平衡数据敏感
    """
    p = torch.sigmoid(pred)
    return -label * torch.log(p + 1e-8) - (1 - label) * torch.log(1 - p + 1e-8)

# MSE损失
def mse_loss(pred, label):
    """
    L = (y - ŷ)²
    
    性质：
    1. 对异常值敏感
    2. 梯度：∂L/∂ŷ = 2(ŷ - y)
    3. 输出可以是任意实数
    """
    return (pred - label) ** 2

"""
为什么GMV不用BCE？

1. GMV是连续值，不是二分类
2. BCE无法处理0和非0的区别
3. MSE可以区分GMV=100和GMV=1000

但MSE有问题：对异常值敏感
解决方案：Huber Loss
"""

def huber_loss(pred, label, delta=1.0):
    """
    结合MSE和MAE的优点
    
    |y - ŷ| <= δ: L = 0.5 * (y - ŷ)²
    |y - ŷ| > δ:  L = δ * |y - ŷ| - 0.5 * δ²
    
    优势：
    1. 小误差：MSE，平滑
    2. 大误差：MAE，不敏感
    """
    diff = torch.abs(pred - label)
    return torch.where(
        diff <= delta,
        0.5 * diff ** 2,
        delta * diff - 0.5 * delta ** 2
    )
```

**追问**：对于GMV预测，为什么不用对数变换？

**答案**：
```python
"""
对数变换的利弊：

优点：
1. 压缩长尾分布
2. 使分布更接近正态
3. 相对误差更有意义

缺点：
1. 无法处理GMV=0的情况
2. 预测时需要指数变换
3. 大额GMV的绝对误差被放大
"""

# 实际方案
def gmv_loss(pred, label):
    """
    混合损失：
    1. 对数空间MSE：处理数量级差异
    2. 原始空间MAE：保证绝对误差
    """
    # 避免log(0)
    log_label = torch.log1p(label)
    log_pred = torch.log1p(F.relu(pred))  # 保证非负
    
    # 对数空间损失
    log_loss = F.mse_loss(log_pred, log_label)
    
    # 原始空间损失
    raw_loss = F.l1_loss(F.relu(pred), label)
    
    return 0.7 * log_loss + 0.3 * raw_loss
```

---

### Q4.2: 多任务损失权重如何确定？为什么用不确定性加权？

**答案**：

```python
"""
损失权重确定方法：

1. 网格搜索：计算量大
2. GradNorm：动态调整
3. 不确定性加权：自动学习
"""

# 不确定性加权（Uncertainty Weighting）
class UncertaintyWeighting(nn.Module):
    """
    论文：Multi-Task Learning Using Uncertainty to Weigh Losses
    
    核心思想：
    每个任务有一个可学习的"不确定性"参数σ
    损失 = (1/2σ²) * L_task + log(σ)
    
    解释：
    - σ大：任务不确定性高，降低损失权重
    - σ小：任务确定性高，提高损失权重
    - log(σ)：防止σ无限大
    """
    
    def __init__(self, num_tasks):
        super().__init__()
        self.log_vars = nn.Parameter(torch.zeros(num_tasks))
    
    def forward(self, losses):
        """
        Args:
            losses: [L_ctr, L_cvr, L_gmv, L_duration]
        """
        total_loss = 0
        
        for i, loss in enumerate(losses):
            # 精度 = exp(-log_var)
            precision = torch.exp(-self.log_vars[i])
            
            # 加权损失
            weighted_loss = precision * loss + self.log_vars[i]
            total_loss += weighted_loss
        
        return total_loss

"""
为什么比手动调参好？

1. 自动适应任务难度
   - 难任务（低AUC）：σ自动增大，降低权重
   - 简单任务（高AUC）：σ自动减小，提高权重

2. 避免人工调参
   - 不需要网格搜索
   - 训练过程中自动调整

3. 理论保证
   - 基于贝叶斯推断
   - 最大化边际似然
"""

# 对比实验
experiments = {
    "manual_weights": {
        "search_auc": 0.7312,
        "ad_auc": 0.7198,
        "recommend_auc": 0.7289,
        "tuning_time": "3天"
    },
    "uncertainty_weighting": {
        "search_auc": 0.7356,
        "ad_auc": 0.7321,
        "recommend_auc": 0.7345,
        "tuning_time": "自动"
    }
}
```

**追问**：不确定性加权会不会导致某些任务被忽略？

**答案**：
```python
"""
问题：log_var可能无限增大，导致某些任务权重趋近于0

解决方案：
"""

class ConstrainedUncertaintyWeighting(nn.Module):
    def __init__(self, num_tasks, min_weight=0.1, max_weight=2.0):
        super().__init__()
        self.log_vars = nn.Parameter(torch.zeros(num_tasks))
        self.min_weight = min_weight
        self.max_weight = max_weight
    
    def forward(self, losses):
        total_loss = 0
        
        for i, loss in enumerate(losses):
            # 限制权重范围
            weight = torch.exp(-self.log_vars[i])
            weight = torch.clamp(weight, self.min_weight, self.max_weight)
            
            weighted_loss = weight * loss + 0.5 * self.log_vars[i]
            total_loss += weighted_loss
        
        return total_loss

# 或者使用帕累托优化
class ParetoOptimization:
    """
    帕累托最优：没有任何任务可以在不损害其他任务的情况下改进
    """
    
    def __init__(self, num_tasks):
        self.num_tasks = num_tasks
    
    def compute_pareto_gradient(self, gradients):
        """
        计算帕累托下降方向
        
        找到一个方向，使所有任务的损失都不增加
        """
        # 求解优化问题
        # min ||d||² s.t. g_i^T d <= 0 for all i
        
        # 使用MGDA（Multiple Gradient Descent Algorithm）
        weights = self.solve_mgda(gradients)
        
        # 加权组合
        pareto_grad = sum(w * g for w, g in zip(weights, gradients))
        
        return pareto_grad
```

---

### Q4.3: 对比学习损失的温度参数为什么选择0.07？

**答案**：

```python
"""
温度参数τ的作用：

softmax(sim/τ) = exp(sim/τ) / Σ exp(sim_j/τ)

τ小：分布尖锐，只关注最相似的负例
τ大：分布平滑，所有负例权重相近
"""

# 温度影响分析
def analyze_temperature(tau):
    """
    不同温度的效果
    """
    similarities = torch.tensor([0.9, 0.5, 0.3, 0.1, -0.1])  # 正例 + 负例
    
    probs = F.softmax(similarities / tau, dim=-1)
    
    return probs

temperatures = {
    0.01: "分布极尖锐，只关注最近邻",
    0.07: "平衡尖锐和平滑，最常用",
    0.5:  "分布较平滑，所有负例权重相近",
    1.0:  "标准softmax，分布平滑"
}

"""
为什么选择0.07？

1. 理论依据
   - SimCLR论文实验：τ∈[0.05, 0.1]效果最好
   - MoCo论文：τ=0.07

2. 实验验证
"""

tau_experiments = {
    0.01: {"auc": 0.7298, "hard_neg_ratio": 0.95},
    0.05: {"auc": 0.7345, "hard_neg_ratio": 0.80},
    0.07: {"auc": 0.7362, "hard_neg_ratio": 0.70},  # 最优
    0.10: {"auc": 0.7351, "hard_neg_ratio": 0.60},
    0.50: {"auc": 0.7289, "hard_neg_ratio": 0.30},
}

"""
3. 直觉解释
   - τ=0.07时，相似度0.9的样本概率是0.3的约100倍
   - 既关注难负例，又不忽略简单负例
"""

# 自适应温度
class AdaptiveTemperature(nn.Module):
    """
    让模型自己学习温度
    """
    
    def __init__(self, init_tau=0.07):
        super().__init__()
        self.log_tau = nn.Parameter(torch.log(torch.tensor(init_tau)))
    
    @property
    def tau(self):
        return torch.exp(self.log_tau)
    
    def forward(self, similarities):
        return F.softmax(similarities / self.tau, dim=-1)
```

---

## 第五章 特征工程

### Q5.1: 用户行为序列如何处理？最大长度为什么选择50？

**答案**：

```python
"""
用户行为序列处理方法：

1. 截断/填充
2. 序列编码（DIN/SIM/ETA）
3. 位置编码
"""

# 序列处理
class UserBehaviorSequence:
    def __init__(self, max_len=50, embed_dim=64):
        self.max_len = max_len
        self.embed_dim = embed_dim
        
        # Item embedding
        self.item_embedding = nn.Embedding(num_items, embed_dim)
        
        # 位置编码
        self.position_encoding = nn.Embedding(max_len, embed_dim)
        
        # 序列编码器
        self.encoder = DINEncoder(embed_dim)
    
    def forward(self, item_ids, target_item):
        """
        Args:
            item_ids: [batch_size, seq_len] 用户历史行为序列
            target_item: [batch_size] 目标商品
        """
        batch_size, seq_len = item_ids.shape
        
        # 1. Embedding
        seq_emb = self.item_embedding(item_ids)  # [B, L, D]
        target_emb = self.item_embedding(target_item)  # [B, D]
        
        # 2. 位置编码
        positions = torch.arange(seq_len, device=item_ids.device)
        pos_emb = self.position_encoding(positions)  # [L, D]
        seq_emb = seq_emb + pos_emb
        
        # 3. DIN注意力
        # 计算历史行为与目标商品的相关性
        attention = torch.matmul(
            seq_emb,  # [B, L, D]
            target_emb.unsqueeze(-1)  # [B, D, 1]
        ).squeeze(-1)  # [B, L]
        
        attention_weights = F.softmax(attention, dim=-1)
        
        # 4. 加权聚合
        user_interest = torch.matmul(
            attention_weights.unsqueeze(1),  # [B, 1, L]
            seq_emb  # [B, L, D]
        ).squeeze(1)  # [B, D]
        
        return user_interest

"""
为什么最大长度选择50？

1. 数据分析
"""
def analyze_sequence_length(sequences):
    lengths = [len(seq) for seq in sequences]
    
    return {
        "mean": np.mean(lengths),
        "median": np.median(lengths),
        "p90": np.percentile(lengths, 90),
        "p95": np.percentile(lengths, 95),
        "p99": np.percentile(lengths, 99),
    }

# 典型结果
length_stats = {
    "mean": 23,
    "median": 18,
    "p90": 45,
    "p95": 62,
    "p99": 128,
}

"""
分析：
- 90%用户行为序列长度 < 45
- 选择50可以覆盖90%用户
- 更长的序列边际收益递减

2. 计算效率
   - 序列长度影响注意力计算复杂度：O(L²)
   - L=50时，计算量可接受
   - L=200时，计算量增加16倍

3. 信息密度
   - 过长序列包含大量噪声
   - 用户近期行为更重要
"""

# 长序列处理方案
class LongSequenceHandler:
    """
    处理超长序列的方法
    """
    
    def __init__(self, max_len=50):
        self.max_len = max_len
    
    def truncate_with_recency(self, sequence):
        """
        保留最近的N个行为
        """
        if len(sequence) <= self.max_len:
            return sequence
        return sequence[-self.max_len:]
    
    def sample_with_recency_bias(self, sequence):
        """
        采样策略：近期行为采样概率高
        """
        if len(sequence) <= self.max_len:
            return sequence
        
        # 指数衰减采样权重
        weights = np.exp(-np.arange(len(sequence)) / 20)
        weights = weights / weights.sum()
        
        indices = np.random.choice(
            len(sequence),
            size=self.max_len,
            replace=False,
            p=weights[::-1]  # 近期权重高
        )
        
        return [sequence[i] for i in sorted(indices)]
    
    def hierarchical_encoding(self, sequence):
        """
        层次编码：将长序列分成多个短序列
        """
        chunks = []
        for i in range(0, len(sequence), self.max_len):
            chunk = sequence[i:i+self.max_len]
            chunks.append(self.encode_chunk(chunk))
        
        # 聚合多个chunk
        return torch.mean(torch.stack(chunks), dim=0)
```

**追问**：如果用户行为序列为空（新用户），如何处理？

**答案**：
```python
class ColdStartUserHandler:
    """
    冷启动用户处理
    """
    
    def __init__(self):
        # 默认用户embedding
        self.default_user_emb = nn.Parameter(torch.randn(64))
        
        # 用户画像embedding
        self.profile_encoder = nn.Sequential(
            nn.Linear(10, 32),
            nn.ReLU(),
            nn.Linear(32, 64)
        )
    
    def handle_cold_start(self, user_profile):
        """
        新用户处理策略：
        1. 使用用户画像生成embedding
        2. 使用默认embedding
        3. 使用相似用户的embedding
        """
        if user_profile is not None:
            # 有画像信息
            return self.profile_encoder(user_profile)
        else:
            # 完全冷启动
            return self.default_user_emb.expand(batch_size, -1)
    
    def find_similar_users(self, user_profile, user_embeddings):
        """
        找相似用户
        """
        profile_emb = self.profile_encoder(user_profile)
        
        # 计算相似度
        similarities = F.cosine_similarity(
            profile_emb.unsqueeze(1),
            user_embeddings.unsqueeze(0),
            dim=-1
        )
        
        # 取Top-K相似用户
        top_k_indices = similarities.topk(10).indices
        
        # 加权平均
        weights = F.softmax(similarities[top_k_indices], dim=-1)
        similar_user_emb = (user_embeddings[top_k_indices] * weights.unsqueeze(-1)).sum(0)
        
        return similar_user_emb
```

---

### Q5.2: 特征Embedding维度为什么选择64？为什么不是32或128？

**答案**：

```python
"""
Embedding维度选择的理论依据：

1. 表达能力
   - 维度太低：无法区分相似的ID
   - 维度太高：过拟合，计算量大

2. 信息论视角
   - 用户ID数量：100万
   - 理论最小维度：log2(100万) ≈ 20
   - 实际需要更高维度捕捉语义

3. 实验验证
"""

dimension_experiments = {
    16: {"auc": 0.7189, "params_m": 3.2, "collision_rate": 0.15},
    32: {"auc": 0.7267, "params_m": 6.4, "collision_rate": 0.05},
    64: {"auc": 0.7356, "params_m": 12.8, "collision_rate": 0.01},  # 最优
    128: {"auc": 0.7362, "params_m": 25.6, "collision_rate": 0.001},
    256: {"auc": 0.7358, "params_m": 51.2, "collision_rate": 0.0001},
}

"""
结论：
- 64维是性价比最高的选择
- 超过64维，AUC提升不明显
- 参数量翻倍，但收益<0.1%
"""

# 不同特征使用不同维度
class AdaptiveEmbedding:
    """
    自适应Embedding维度
    
    高频特征：高维度
    低频特征：低维度
    """
    
    def __init__(self, num_items, freq_thresholds):
        self.embeddings = nn.ModuleDict()
        
        # 高频商品：128维
        self.embeddings['high'] = nn.Embedding(
            num_embeddings=freq_thresholds['high'],
            embedding_dim=128
        )
        
        # 中频商品：64维
        self.embeddings['mid'] = nn.Embedding(
            num_embeddings=freq_thresholds['mid'],
            embedding_dim=64
        )
        
        # 低频商品：32维
        self.embeddings['low'] = nn.Embedding(
            num_embeddings=freq_thresholds['low'],
            embedding_dim=32
        )
        
        # 投影到统一维度
        self.projectors = nn.ModuleDict({
            'high': nn.Identity(),
            'mid': nn.Linear(64, 128),
            'low': nn.Linear(32, 128)
        })
    
    def forward(self, item_ids, freq_labels):
        """
        Args:
            item_ids: 商品ID
            freq_labels: 频率标签 ['high', 'mid', 'low']
        """
        batch_size = item_ids.size(0)
        output = torch.zeros(batch_size, 128, device=item_ids.device)
        
        for freq in ['high', 'mid', 'low']:
            mask = (freq_labels == freq)
            if mask.sum() > 0:
                emb = self.embeddings[freq](item_ids[mask])
                output[mask] = self.projectors[freq](emb)
        
        return output
```

**追问**：Embedding碰撞率是什么？如何计算？

**答案**：
```python
def compute_collision_rate(embeddings, num_samples=10000):
    """
    Embedding碰撞率
    
    定义：两个不同的ID映射到相同或非常相似的embedding的比例
    
    影响：
    - 碰撞率高：模型无法区分不同ID
    - 碰撞率低：每个ID有独特的表示
    """
    # 随机采样ID对
    id_pairs = torch.randint(0, num_items, (num_samples, 2))
    
    # 计算embedding相似度
    emb1 = embeddings(id_pairs[:, 0])
    emb2 = embeddings(id_pairs[:, 1])
    
    # 余弦相似度
    cos_sim = F.cosine_similarity(emb1, emb2, dim=-1)
    
    # 碰撞定义：相似度 > 0.95
    collision_rate = (cos_sim > 0.95).float().mean()
    
    return collision_rate

"""
维度与碰撞率的关系：

维度=16: 碰撞率=15%（不可接受）
维度=32: 碰撞率=5%（勉强接受）
维度=64: 碰撞率=1%（可接受）
维度=128: 碰撞率=0.1%（优秀）
"""
```

---

### Q5.3: 如何处理特征穿越问题？

**答案**：

```python
"""
特征穿越定义：
训练时使用了未来信息，导致离线AUC虚高，上线效果差

常见穿越场景：
1. 后验统计特征（如：商品历史CTR）
2. 时间相关特征（如：用户当日点击次数）
3. 跨场景特征泄露
"""

class FeatureLeakageDetector:
    """
    特征穿越检测器
    """
    
    def __init__(self):
        self.suspicious_features = []
    
    def detect_temporal_leakage(self, feature_name, feature_values, timestamps):
        """
        检测时间穿越
        
        方法：特征值是否依赖未来数据
        """
        # 按时间排序
        sorted_indices = np.argsort(timestamps)
        sorted_values = feature_values[sorted_indices]
        
        # 计算特征的自相关性
        # 如果特征穿越，未来值会高度相关
        autocorr = np.corrcoef(sorted_values[:-1], sorted_values[1:])[0, 1]
        
        if autocorr > 0.95:
            self.suspicious_features.append((feature_name, "temporal_leakage", autocorr))
        
        return autocorr
    
    def detect_posterior_leakage(self, feature_name, feature_values, labels):
        """
        检测后验穿越
        
        方法：特征与标签的相关性是否异常高
        """
        corr = np.corrcoef(feature_values, labels)[0, 1]
        
        if abs(corr) > 0.9:
            self.suspicious_features.append((feature_name, "posterior_leakage", corr))
        
        return corr

# 修复方案
class FeatureLeakageFixer:
    """
    特征穿越修复
    """
    
    def __init__(self):
        self.feature_stats_history = {}
    
    def fix_posterior_feature(self, feature_name, feature_values, timestamps, window=7):
        """
        修复后验特征
        
        方法：使用历史窗口内的统计值
        """
        fixed_values = np.zeros_like(feature_values)
        
        for i, ts in enumerate(timestamps):
            # 使用窗口前的数据
            window_start = ts - window * 86400
            window_end = ts - 1  # 不包含当前时刻
            
            # 计算历史统计
            mask = (timestamps >= window_start) & (timestamps < window_end)
            if mask.sum() > 0:
                fixed_values[i] = np.mean(feature_values[mask])
            else:
                fixed_values[i] = np.mean(feature_values)  # 全局均值
        
        return fixed_values
    
    def fix_time_feature(self, feature_name, feature_values, timestamps):
        """
        修复时间特征
        
        方法：使用截止到前一时刻的累计值
        """
        fixed_values = np.zeros_like(feature_values)
        
        # 按时间排序
        sorted_indices = np.argsort(timestamps)
        
        cumulative = 0
        for i, idx in enumerate(sorted_indices):
            fixed_values[idx] = cumulative
            cumulative += feature_values[idx]
        
        return fixed_values

# 特征穿越检测流程
def detect_and_fix_leakage(samples):
    """
    完整的穿越检测和修复流程
    """
    detector = FeatureLeakageDetector()
    fixer = FeatureLeakageFixer()
    
    # 1. 检测
    for feature_name in samples.columns:
        if feature_name.endswith('_stat'):  # 统计特征
            detector.detect_posterior_leakage(
                feature_name,
                samples[feature_name].values,
                samples['label'].values
            )
        
        if feature_name.endswith('_count'):  # 计数特征
            detector.detect_temporal_leakage(
                feature_name,
                samples[feature_name].values,
                samples['timestamp'].values
            )
    
    # 2. 修复
    for feature_name, leakage_type, _ in detector.suspicious_features:
        if leakage_type == "posterior_leakage":
            samples[feature_name] = fixer.fix_posterior_feature(
                feature_name,
                samples[feature_name].values,
                samples['timestamp'].values
            )
        elif leakage_type == "temporal_leakage":
            samples[feature_name] = fixer.fix_time_feature(
                feature_name,
                samples[feature_name].values,
                samples['timestamp'].values
            )
    
    return samples
```

---

## 第六章 用户行为序列

### Q6.1: DIN、SIM、ETA三种序列建模方法的区别和适用场景？

**答案**：

```python
"""
三种方法的核心区别：

DIN (Deep Interest Network):
- 思想：注意力机制，关注与目标相关的历史行为
- 复杂度：O(L)
- 适用：短序列（<100）

SIM (Sequential Interest Model):
- 思想：两阶段检索 + 精排
- 复杂度：O(L) + O(K)
- 适用：长序列（100-10000）

ETA (End-to-End Target Attention):
- 思想：端到端目标注意力
- 复杂度：O(L)
- 适用：中等序列（50-500）
"""

# DIN实现
class DIN(nn.Module):
    """
    Deep Interest Network
    
    核心：局部激活单元
    """
    
    def __init__(self, embed_dim=64):
        super().__init__()
        self.activation = nn.Sequential(
            nn.Linear(embed_dim * 4, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
    
    def forward(self, seq_emb, target_emb):
        """
        Args:
            seq_emb: [B, L, D] 历史行为序列
            target_emb: [B, D] 目标商品
        """
        B, L, D = seq_emb.shape
        
        # 扩展目标
        target_expanded = target_emb.unsqueeze(1).expand(-1, L, -1)
        
        # 拼接特征
        concat = torch.cat([
            seq_emb,
            target_expanded,
            seq_emb - target_expanded,
            seq_emb * target_expanded
        ], dim=-1)  # [B, L, 4D]
        
        # 计算注意力
        attention = self.activation(concat).squeeze(-1)  # [B, L]
        attention_weights = F.softmax(attention, dim=-1)
        
        # 加权聚合
        user_interest = torch.matmul(
            attention_weights.unsqueeze(1),
            seq_emb
        ).squeeze(1)  # [B, D]
        
        return user_interest

# SIM实现
class SIM(nn.Module):
    """
    Sequential Interest Model
    
    两阶段：
    1. GSU (General Search Unit)：快速检索Top-K相关行为
    2. ESU (Exact Search Unit)：精确建模
    """
    
    def __init__(self, embed_dim=64, top_k=50):
        super().__init__()
        self.top_k = top_k
        
        # GSU：使用简单的内积检索
        self.gsu = None  # 可以用FAISS加速
        
        # ESU：精确注意力
        self.esu = DIN(embed_dim)
    
    def forward(self, seq_emb, target_emb, seq_mask=None):
        B, L, D = seq_emb.shape
        
        # GSU：检索Top-K
        similarity = torch.matmul(
            seq_emb,
            target_emb.unsqueeze(-1)
        ).squeeze(-1)  # [B, L]
        
        if seq_mask is not None:
            similarity = similarity.masked_fill(~seq_mask, -1e9)
        
        # 取Top-K
        top_k_values, top_k_indices = similarity.topk(
            min(self.top_k, L),
            dim=-1
        )
        
        # 收集Top-K行为
        top_k_emb = torch.gather(
            seq_emb,
            1,
            top_k_indices.unsqueeze(-1).expand(-1, -1, D)
        )
        
        # ESU：精确建模
        user_interest = self.esu(top_k_emb, target_emb)
        
        return user_interest

# ETA实现
class ETA(nn.Module):
    """
    End-to-End Target Attention
    
    核心：端到端优化，无需两阶段
    """
    
    def __init__(self, embed_dim=64, num_heads=4):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim,
            num_heads,
            batch_first=True
        )
    
    def forward(self, seq_emb, target_emb, seq_mask=None):
        """
        Args:
            seq_emb: [B, L, D]
            target_emb: [B, D]
            seq_mask: [B, L]
        """
        # 目标作为Query
        query = target_emb.unsqueeze(1)  # [B, 1, D]
        
        # 序列作为Key和Value
        key = value = seq_emb
        
        # 注意力
        attn_output, attn_weights = self.attention(
            query, key, value,
            key_padding_mask=~seq_mask if seq_mask is not None else None
        )
        
        return attn_output.squeeze(1), attn_weights

"""
适用场景对比：
"""

scenarios = {
    "short_sequence": {
        "length": "< 100",
        "method": "DIN",
        "reason": "序列短，全量注意力可行"
    },
    "medium_sequence": {
        "length": "100 - 500",
        "method": "ETA",
        "reason": "中等长度，端到端优化"
    },
    "long_sequence": {
        "length": "> 500",
        "method": "SIM",
        "reason": "长序列，需要两阶段检索"
    }
}
```

---

### Q6.2: 用户行为序列中，如何处理行为的时间信息？

**答案**：

```python
"""
时间信息的重要性：
1. 用户兴趣随时间变化
2. 近期行为更重要
3. 时间间隔有语义意义
"""

# 方法1：位置编码
class PositionalEncoding(nn.Module):
    """
    使用位置表示时间顺序
    """
    
    def __init__(self, embed_dim, max_len=100):
        super().__init__()
        self.pos_embedding = nn.Embedding(max_len, embed_dim)
    
    def forward(self, seq_emb):
        B, L, D = seq_emb.shape
        positions = torch.arange(L, device=seq_emb.device)
        pos_emb = self.pos_embedding(positions)
        return seq_emb + pos_emb

# 方法2：时间间隔编码
class TimeIntervalEncoding(nn.Module):
    """
    编码行为之间的时间间隔
    """
    
    def __init__(self, embed_dim, max_interval=365):
        super().__init__()
        self.interval_embedding = nn.Embedding(max_interval, embed_dim)
        self.time_decay = nn.Parameter(torch.tensor(0.1))
    
    def forward(self, seq_emb, timestamps, current_time):
        """
        Args:
            seq_emb: [B, L, D]
            timestamps: [B, L] 行为发生时间
            current_time: [B] 当前时间
        """
        # 计算时间间隔（天）
        intervals = (current_time.unsqueeze(1) - timestamps) / 86400
        intervals = intervals.clamp(0, 365).long()
        
        # 时间间隔embedding
        interval_emb = self.interval_embedding(intervals)
        
        # 时间衰减
        decay = torch.exp(-self.time_decay * intervals.float())
        
        return seq_emb + interval_emb, decay

# 方法3：时间感知注意力
class TimeAwareAttention(nn.Module):
    """
    时间感知的注意力机制
    """
    
    def __init__(self, embed_dim):
        super().__init__()
        self.time_encoder = nn.Sequential(
            nn.Linear(1, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
    
    def forward(self, seq_emb, target_emb, timestamps, current_time):
        B, L, D = seq_emb.shape
        
        # 内容相似度
        content_sim = torch.matmul(
            seq_emb,
            target_emb.unsqueeze(-1)
        ).squeeze(-1)  # [B, L]
        
        # 时间衰减
        intervals = (current_time.unsqueeze(1) - timestamps).float()
        time_decay = self.time_encoder(intervals.unsqueeze(-1)).squeeze(-1)
        time_decay = torch.exp(-time_decay)
        
        # 综合注意力
        attention = content_sim + time_decay
        attention_weights = F.softmax(attention, dim=-1)
        
        # 加权聚合
        user_interest = torch.matmul(
            attention_weights.unsqueeze(1),
            seq_emb
        ).squeeze(1)
        
        return user_interest

# 方法4：时间位置混合编码
class HybridTimeEncoding(nn.Module):
    """
    混合位置和时间编码
    """
    
    def __init__(self, embed_dim):
        super().__init__()
        self.pos_embedding = nn.Embedding(100, embed_dim)
        self.time_embedding = nn.Embedding(365, embed_dim)
        
        # 融合权重
        self.alpha = nn.Parameter(torch.tensor(0.5))
    
    def forward(self, seq_emb, positions, timestamps, current_time):
        # 位置编码
        pos_emb = self.pos_embedding(positions)
        
        # 时间编码
        intervals = ((current_time.unsqueeze(1) - timestamps) / 86400).clamp(0, 364).long()
        time_emb = self.time_embedding(intervals)
        
        # 混合
        combined = self.alpha * pos_emb + (1 - self.alpha) * time_emb
        
        return seq_emb + combined
```

---

## 第七章 推理与服务

### Q7.1: 模型上线后，如何保证P99延迟在50ms以内？

**答案**：

```python
"""
延迟优化策略：

1. 模型层面
2. 系统层面
3. 架构层面
"""

# 1. 模型量化
class ModelQuantization:
    """
    INT8量化
    """
    
    def quantize_dynamic(self, model):
        """
        动态量化：运行时量化激活值
        加速比：2-3x
        精度损失：<0.5%
        """
        return torch.quantization.quantize_dynamic(
            model,
            {nn.Linear},
            dtype=torch.qint8
        )
    
    def quantize_static(self, model, calibration_data):
        """
        静态量化：预先量化权重和激活值
        加速比：3-4x
        精度损失：<1%
        """
        model.qconfig = torch.quantization.get_default_qconfig('fbgemm')
        model_prepared = torch.quantization.prepare(model)
        
        # 校准
        for data in calibration_data:
            model_prepared(data)
        
        model_quantized = torch.quantization.convert(model_prepared)
        return model_quantized

# 2. 算子融合
class OperatorFusion:
    """
    算子融合：减少kernel launch开销
    """
    
    def fuse_linear_relu(self, model):
        """
        Linear + ReLU → FusedLinearReLU
        """
        for name, module in model.named_modules():
            if isinstance(module, nn.Sequential):
                for i in range(len(module) - 1):
                    if isinstance(module[i], nn.Linear) and isinstance(module[i+1], nn.ReLU):
                        # 替换为融合算子
                        module[i] = nn.FusedLinearReLU(module[i])
                        module[i+1] = nn.Identity()
        return model

# 3. 批处理优化
class BatchOptimization:
    """
    批处理策略
    """
    
    def __init__(self, max_batch_size=1024, timeout_ms=5):
        self.max_batch_size = max_batch_size
        self.timeout_ms = timeout_ms
        self.request_queue = []
    
    def dynamic_batching(self, request):
        """
        动态批处理：
        - 累积请求直到batch_size或超时
        """
        self.request_queue.append(request)
        
        start_time = time.time()
        
        while len(self.request_queue) < self.max_batch_size:
            if (time.time() - start_time) * 1000 > self.timeout_ms:
                break
            time.sleep(0.001)
        
        batch = self.request_queue[:]
        self.request_queue = []
        
        return batch

# 4. 缓存策略
class InferenceCache:
    """
    推理缓存
    """
    
    def __init__(self, cache_size=1000000, ttl=300):
        self.cache = {}
        self.cache_size = cache_size
        self.ttl = ttl
    
    def get_user_embedding(self, user_id):
        """
        缓存用户embedding
        """
        if user_id in self.cache:
            emb, timestamp = self.cache[user_id]
            if time.time() - timestamp < self.ttl:
                return emb
        
        return None
    
    def set_user_embedding(self, user_id, embedding):
        """
        设置缓存
        """
        if len(self.cache) >= self.cache_size:
            # LRU淘汰
            oldest_key = min(self.cache.keys(), key=lambda k: self.cache[k][1])
            del self.cache[oldest_key]
        
        self.cache[user_id] = (embedding, time.time())

# 5. 延迟分解与优化
class LatencyBreakdown:
    """
    延迟分解分析
    """
    
    def analyze(self, model, input_data):
        """
        分解各阶段延迟
        """
        timings = {}
        
        # 特征提取
        start = time.time()
        features = self.extract_features(input_data)
        timings['feature_extraction'] = time.time() - start
        
        # Embedding查找
        start = time.time()
        embeddings = self.lookup_embeddings(features)
        timings['embedding_lookup'] = time.time() - start
        
        # 模型前向
        start = time.time()
        outputs = model(embeddings)
        timings['model_forward'] = time.time() - start
        
        # 后处理
        start = time.time()
        results = self.postprocess(outputs)
        timings['postprocess'] = time.time() - start
        
        return timings

"""
典型延迟分布：
{
    'feature_extraction': 3ms,
    'embedding_lookup': 8ms,
    'model_forward': 25ms,
    'postprocess': 2ms,
    'total': 38ms
}

优化重点：embedding_lookup和model_forward
"""
```

---

### Q7.2: 如何设计动态路由机制，实现算力-效果帕累托最优？

**答案**：

```python
"""
动态路由核心思想：
- 简单请求：用小模型
- 复杂请求：用大模型
- 实现算力与效果的平衡
"""

class DynamicRouter:
    """
    动态路由器
    """
    
    def __init__(self):
        # 模型层级
        self.models = {
            'small': SmallModel(),      # 2层，延迟5ms
            'medium': MediumModel(),    # 4层，延迟15ms
            'large': LargeModel(),      # 8层，延迟35ms
        }
        
        # 置信度模型
        self.confidence_model = ConfidenceModel()
        
        # 路由阈值
        self.thresholds = {
            'high': 0.85,
            'low': 0.60
        }
    
    def route(self, request):
        """
        路由决策
        """
        # 1. 计算场景置信度
        confidence = self.confidence_model(request)
        
        # 2. 根据置信度选择模型
        if confidence > self.thresholds['high']:
            # 高置信度：用户意图明确，用小模型
            model_tier = 'small'
        elif confidence > self.thresholds['low']:
            # 中置信度：用中等模型
            model_tier = 'medium'
        else:
            # 低置信度：用户意图不明确，用大模型
            model_tier = 'large'
        
        # 3. 探索（3%流量随机路由）
        if random.random() < 0.03:
            model_tier = random.choice(['small', 'medium', 'large'])
        
        return self.models[model_tier], model_tier

class ConfidenceModel(nn.Module):
    """
    场景置信度模型
    
    输入：用户特征、商品特征、上下文特征
    输出：置信度 [0, 1]
    """
    
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
    
    def forward(self, request):
        # 提取特征
        features = self.extract_features(request)
        
        # 计算置信度
        confidence = self.encoder(features)
        
        return confidence
    
    def extract_features(self, request):
        """
        提取影响置信度的特征
        """
        features = []
        
        # 用户活跃度
        features.append(request['user_activity'])
        
        # 商品热度
        features.append(request['item_popularity'])
        
        # 历史点击率
        features.append(request['user_ctr'])
        
        # 场景特征
        features.append(request['scene_id'])
        
        return torch.tensor(features)

# 路由效果统计
class RoutingStats:
    def __init__(self):
        self.stats = defaultdict(lambda: defaultdict(list))
    
    def record(self, model_tier, scene, latency, ctr):
        self.stats[model_tier][scene].append({
            'latency': latency,
            'ctr': ctr
        })
    
    def report(self):
        for tier in self.stats:
            for scene in self.stats[tier]:
                records = self.stats[tier][scene]
                print(f"{tier} - {scene}:")
                print(f"  Avg Latency: {np.mean([r['latency'] for r in records]):.2f}ms")
                print(f"  Avg CTR: {np.mean([r['ctr'] for r in records]):.4f}")

"""
路由效果示例：
{
    'small': {
        'search': {'latency': 5.2, 'ctr': 0.052},
        'recommend': {'latency': 5.8, 'ctr': 0.078}
    },
    'medium': {
        'search': {'latency': 15.3, 'ctr': 0.055},
        'recommend': {'latency': 16.1, 'ctr': 0.082}
    },
    'large': {
        'search': {'latency': 35.8, 'ctr': 0.058},
        'recommend': {'latency': 38.2, 'ctr': 0.086}
    }
}

结论：
- 小模型覆盖60%流量，延迟5ms
- 中模型覆盖30%流量，延迟15ms
- 大模型覆盖10%流量，延迟35ms
- 平均延迟：0.6*5 + 0.3*15 + 0.1*35 = 11ms
"""
```

---

## 第八章 性能优化

### Q8.1: 训练时GPU显存不足怎么办？

**答案**：

```python
"""
显存优化策略：

1. 梯度检查点
2. 混合精度训练
3. 梯度累积
4. 数据并行优化
"""

# 1. 梯度检查点
class GradientCheckpointing:
    """
    以计算换显存
    
    原理：不保存中间激活值，反向传播时重新计算
    显存节省：50-70%
    计算开销：+20-30%
    """
    
    def apply(self, model):
        from torch.utils.checkpoint import checkpoint
        
        class CheckpointedModule(nn.Module):
            def __init__(self, module):
                super().__init__()
                self.module = module
            
            def forward(self, x):
                return checkpoint(self.module, x)
        
        # 对每个block应用检查点
        for name, module in model.named_modules():
            if 'block' in name or 'layer' in name:
                setattr(model, name, CheckpointedModule(module))
        
        return model

# 2. 混合精度训练
class MixedPrecisionTraining:
    """
    FP16混合精度
    
    显存节省：约50%
    加速比：1.5-2x
    """
    
    def __init__(self, model, optimizer):
        self.model = model
        self.optimizer = optimizer
        self.scaler = torch.cuda.amp.GradScaler()
    
    def train_step(self, batch):
        self.optimizer.zero_grad()
        
        # 前向传播（FP16）
        with torch.cuda.amp.autocast():
            loss = self.model(batch)
        
        # 反向传播（梯度缩放）
        self.scaler.scale(loss).backward()
        
        # 梯度裁剪
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        
        # 参数更新
        self.scaler.step(self.optimizer)
        self.scaler.update()
        
        return loss.item()

# 3. 梯度累积
class GradientAccumulation:
    """
    梯度累积
    
    用途：增大有效batch size
    """
    
    def __init__(self, accumulation_steps=4):
        self.accumulation_steps = accumulation_steps
        self.step_count = 0
    
    def should_step(self):
        self.step_count += 1
        return self.step_count % self.accumulation_steps == 0
    
    def train_step(self, model, optimizer, batch):
        loss = model(batch) / self.accumulation_steps
        loss.backward()
        
        if self.should_step():
            optimizer.step()
            optimizer.zero_grad()

# 4. Embedding优化
class EmbeddingOptimization:
    """
    Embedding层显存优化
    """
    
    def __init__(self, num_embeddings, embedding_dim):
        # 方案1：使用FP16 Embedding
        self.embedding_fp16 = nn.Embedding(num_embeddings, embedding_dim)
        self.embedding_fp16.weight = nn.Parameter(
            self.embedding_fp16.weight.half()
        )
        
        # 方案2：使用稀疏Embedding（仅更新使用的行）
        self.embedding_sparse = nn.Embedding(
            num_embeddings, embedding_dim, sparse=True
        )
        
        # 方案3：特征哈希（减少embedding表大小）
        self.hash_bucket_size = num_embeddings // 4
        self.embedding_hashed = nn.Embedding(self.hash_bucket_size, embedding_dim)
    
    def forward_hashed(self, indices):
        # 哈希到较小的空间
        hashed_indices = indices % self.hash_bucket_size
        return self.embedding_hashed(hashed_indices)

# 5. 显存监控
class MemoryMonitor:
    def __init__(self):
        self.memory_history = []
    
    def log_memory(self, stage):
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        
        self.memory_history.append({
            'stage': stage,
            'allocated': allocated,
            'reserved': reserved
        })
        
        print(f"[{stage}] Allocated: {allocated:.2f}GB, Reserved: {reserved:.2f}GB")
    
    def find_memory_peak(self):
        peak = max(self.memory_history, key=lambda x: x['allocated'])
        print(f"Memory peak at {peak['stage']}: {peak['allocated']:.2f}GB")
        return peak
```

---

### Q8.2: 模型上线后性能下降怎么排查？

**答案**：

```python
"""
性能下降排查清单：

1. 数据分布变化
2. 特征缺失
3. 模型退化
4. 系统问题
"""

class PerformanceDebugger:
    """
    性能调试器
    """
    
    def __init__(self, model, baseline_metrics):
        self.model = model
        self.baseline = baseline_metrics
    
    def diagnose(self, current_metrics):
        """
        诊断性能下降原因
        """
        issues = []
        
        # 1. 检查数据分布
        data_drift = self.check_data_drift()
        if data_drift['severity'] > 0.1:
            issues.append({
                'type': 'data_drift',
                'severity': data_drift['severity'],
                'details': data_drift
            })
        
        # 2. 检查特征缺失
        feature_missing = self.check_feature_missing()
        if feature_missing['missing_rate'] > 0.05:
            issues.append({
                'type': 'feature_missing',
                'missing_rate': feature_missing['missing_rate'],
                'missing_features': feature_missing['features']
            })
        
        # 3. 检查模型校准
        calibration = self.check_calibration()
        if calibration['ece'] > 0.05:
            issues.append({
                'type': 'calibration_drift',
                'ece': calibration['ece']
            })
        
        # 4. 检查场景分布
        scene_distribution = self.check_scene_distribution()
        if scene_distribution['divergence'] > 0.1:
            issues.append({
                'type': 'scene_distribution_change',
                'divergence': scene_distribution['divergence']
            })
        
        return issues
    
    def check_data_drift(self):
        """
        检查数据分布漂移
        """
        # 计算特征分布的KL散度
        drift_scores = {}
        
        for feature in self.features:
            current_dist = self.compute_distribution(self.current_data[feature])
            baseline_dist = self.compute_distribution(self.baseline_data[feature])
            
            kl = kl_divergence(current_dist, baseline_dist)
            drift_scores[feature] = kl
        
        return {
            'severity': max(drift_scores.values()),
            'feature_drifts': drift_scores
        }
    
    def check_feature_missing(self):
        """
        检查特征缺失率
        """
        missing_stats = {}
        
        for feature in self.features:
            missing_rate = (self.current_data[feature].isna().sum() / 
                          len(self.current_data))
            missing_stats[feature] = missing_rate
        
        high_missing = [f for f, r in missing_stats.items() if r > 0.05]
        
        return {
            'missing_rate': max(missing_stats.values()),
            'features': high_missing
        }
    
    def check_calibration(self):
        """
        检查模型校准
        """
        predictions = self.model.predict(self.current_data)
        labels = self.current_data['label']
        
        # 计算ECE
        ece = self.compute_ece(predictions, labels)
        
        return {'ece': ece}
    
    def suggest_fixes(self, issues):
        """
        根据诊断结果给出修复建议
        """
        fixes = []
        
        for issue in issues:
            if issue['type'] == 'data_drift':
                fixes.append({
                    'action': 'retrain',
                    'priority': 'high',
                    'description': '数据分布漂移严重，建议重新训练模型'
                })
            
            elif issue['type'] == 'feature_missing':
                fixes.append({
                    'action': 'fix_pipeline',
                    'priority': 'high',
                    'description': f"特征缺失率高: {issue['missing_features']}"
                })
            
            elif issue['type'] == 'calibration_drift':
                fixes.append({
                    'action': 'recalibrate',
                    'priority': 'medium',
                    'description': '模型校准偏差大，建议重新校准'
                })
            
            elif issue['type'] == 'scene_distribution_change':
                fixes.append({
                    'action': 'adjust_weights',
                    'priority': 'medium',
                    'description': '场景分布变化，建议调整场景权重'
                })
        
        return fixes
```

---

## 第九章 上线与A/B测试

### Q9.1: 如何设计多场景的A/B实验？

**答案**：

```python
"""
多场景A/B实验的挑战：

1. 场景间溢出效应
2. 用户跨场景行为
3. 预算/库存联动
"""

class MultiSceneABExperiment:
    """
    多场景A/B实验设计
    """
    
    def __init__(self):
        # 正交分层设计
        self.layers = {
            'layer_0': 'baseline',      # 基础层（holdout）
            'layer_1': 'search',        # 搜索实验层
            'layer_2': 'ad',            # 广告实验层
            'layer_3': 'recommend',     # 推荐实验层
        }
        
        # 流量分配
        self.traffic_allocation = {
            'holdout': 0.10,            # 10%留作长期对照
            'search_experiment': 0.05,  # 搜索实验5%
            'ad_experiment': 0.05,      # 广告实验5%
            'recommend_experiment': 0.05,  # 推荐实验5%
        }
    
    def assign_user(self, user_id):
        """
        用户分流
        
        关键：同一用户在所有场景使用相同策略
        """
        # 使用用户ID哈希
        hash_value = hash(user_id) % 100
        
        if hash_value < 10:
            return 'holdout'
        elif hash_value < 15:
            return 'search_experiment'
        elif hash_value < 20:
            return 'ad_experiment'
        elif hash_value < 25:
            return 'recommend_experiment'
        else:
            return 'control'
    
    def design_experiment(self, experiment_config):
        """
        实验设计
        """
        return {
            'experiment_id': experiment_config['id'],
            'start_time': experiment_config['start_time'],
            'end_time': experiment_config['end_time'],
            'metrics': {
                'primary': ['GMV', 'CTR', 'CVR'],
                'secondary': ['时长', '留存'],
                'guardrail': ['延迟', '跳出率', '投诉率']
            },
            'layers': self.design_layers(experiment_config),
            'traffic': self.design_traffic(experiment_config)
        }
    
    def design_layers(self, config):
        """
        层级设计
        
        原则：不同场景的实验正交
        """
        layers = []
        
        for scene in ['search', 'ad', 'recommend']:
            if config.get(f'{scene}_enabled', False):
                layers.append({
                    'name': f'{scene}_layer',
                    'scene': scene,
                    'treatment': config[f'{scene}_treatment'],
                    'control': config[f'{scene}_control'],
                    'traffic_split': config.get(f'{scene}_traffic', 0.05)
                })
        
        return layers
    
    def control_spillover(self):
        """
        控制溢出效应
        """
        return {
            # 用户级隔离
            'user_isolation': True,
            
            # 预算隔离
            'budget_isolation': {
                'ad_experiment_budget': 'independent',
                'budget_smoothing': True
            },
            
            # 库存隔离
            'inventory_isolation': {
                'recommend_queue': 'separate',
                'ad_slots': 'separate'
            }
        }

# 实验分析
class ExperimentAnalyzer:
    def __init__(self):
        self.cuped = CUPED()
        self.did = DifferenceInDifferences()
    
    def analyze(self, experiment_data):
        """
        实验分析
        """
        results = {}
        
        for scene in ['search', 'ad', 'recommend']:
            # 提取该场景数据
            scene_data = experiment_data[scene]
            
            # 计算基础指标
            metrics = self.compute_metrics(scene_data)
            
            # CUPED方差缩减
            metrics_cuped = self.cuped.adjust(
                metrics['treatment'],
                metrics['control'],
                metrics['pre_treatment'],
                metrics['pre_control']
            )
            
            # 显著性检验
            significance = self.significance_test(metrics_cuped)
            
            results[scene] = {
                'metrics': metrics_cuped,
                'significance': significance,
                'lift': self.compute_lift(metrics_cuped)
            }
        
        # 计算整体效果
        results['overall'] = self.compute_overall(results)
        
        return results
    
    def compute_overall(self, scene_results):
        """
        计算整体效果
        
        考虑场景间的相互影响
        """
        # 加权平均
        weights = {'search': 0.35, 'ad': 0.30, 'recommend': 0.35}
        
        overall_lift = sum(
            weights[scene] * scene_results[scene]['lift']['GMV']
            for scene in weights
        )
        
        # 检查场景蚕食
        cannibalization = self.check_cannibalization(scene_results)
        
        return {
            'overall_lift': overall_lift,
            'cannibalization': cannibalization
        }
    
    def check_cannibalization(self, results):
        """
        检查场景蚕食
        
        如果某场景提升导致其他场景下降，说明存在蚕食
        """
        cannibalization = {}
        
        for scene in ['search', 'ad', 'recommend']:
            lift = results[scene]['lift']['GMV']
            other_lift = sum(
                results[s]['lift']['GMV']
                for s in ['search', 'ad', 'recommend']
                if s != scene
            ) / 2
            
            # 如果本场景提升但其他场景下降
            if lift > 0 and other_lift < 0:
                cannibalization[scene] = {
                    'self_lift': lift,
                    'other_lift': other_lift,
                    'severity': abs(other_lift) / lift
                }
        
        return cannibalization
```

---

### Q9.2: 如何设置A/B实验的熔断机制？

**答案**：

```python
"""
熔断机制设计：

目的：快速发现并止损异常实验
"""

class CircuitBreaker:
    """
    熔断器
    """
    
    def __init__(self, config):
        self.config = config
        self.metrics_history = []
        self.triggered = False
        self.trigger_reason = None
    
    def check(self, current_metrics):
        """
        检查是否触发熔断
        """
        # 1. 检查核心指标下跌
        for metric in self.config['core_metrics']:
            threshold = self.config['thresholds'][metric]
            
            if current_metrics[metric] < threshold['min']:
                self.trigger(
                    f"{metric} below threshold: {current_metrics[metric]} < {threshold['min']}"
                )
                return True
        
        # 2. 检查护栏指标
        for metric in self.config['guardrail_metrics']:
            threshold = self.config['thresholds'][metric]
            
            if current_metrics[metric] > threshold['max']:
                self.trigger(
                    f"{metric} above threshold: {current_metrics[metric]} > {threshold['max']}"
                )
                return True
        
        # 3. 检查异常波动
        if self.detect_anomaly(current_metrics):
            self.trigger("Anomaly detected in metrics")
            return True
        
        # 记录历史
        self.metrics_history.append(current_metrics)
        
        return False
    
    def detect_anomaly(self, current):
        """
        异常检测
        """
        if len(self.metrics_history) < 10:
            return False
        
        # 计算历史均值和标准差
        history = pd.DataFrame(self.metrics_history[-100:])
        
        for metric in current:
            mean = history[metric].mean()
            std = history[metric].std()
            
            # 3σ规则
            if abs(current[metric] - mean) > 3 * std:
                return True
        
        return False
    
    def trigger(self, reason):
        """
        触发熔断
        """
        self.triggered = True
        self.trigger_reason = reason
        self.trigger_time = datetime.now()
        
        # 发送告警
        self.send_alert(reason)
        
        # 自动回滚
        self.rollback()
    
    def rollback(self):
        """
        自动回滚
        """
        # 切换到对照组模型
        self.switch_to_control()
        
        # 记录日志
        self.log_incident()

# 典型熔断配置
circuit_breaker_config = {
    'core_metrics': ['GMV', 'CTR', 'CVR'],
    'guardrail_metrics': ['latency_p99', 'error_rate', 'complaint_rate'],
    'thresholds': {
        'GMV': {'min': -0.03},      # GMV下跌不超过3%
        'CTR': {'min': -0.02},      # CTR下跌不超过2%
        'CVR': {'min': -0.02},      # CVR下跌不超过2%
        'latency_p99': {'max': 100}, # P99延迟不超过100ms
        'error_rate': {'max': 0.01}, # 错误率不超过1%
        'complaint_rate': {'max': 0.001}  # 投诉率不超过0.1%
    },
    'observation_window': 3600,  # 1小时观察窗口
    'min_samples': 10000         # 最小样本量
}
```

---

## 第十章 异常处理与监控

### Q10.1: 如何监控模型在线效果？

**答案**：

```python
"""
在线监控体系：

1. 实时指标监控
2. 数据质量监控
3. 模型性能监控
4. 业务效果监控
"""

class OnlineMonitor:
    """
    在线监控器
    """
    
    def __init__(self):
        self.metrics_collector = MetricsCollector()
        self.anomaly_detector = AnomalyDetector()
        self.alert_manager = AlertManager()
    
    def monitor_realtime(self):
        """
        实时监控
        """
        while True:
            # 收集指标
            metrics = self.collect_metrics()
            
            # 异常检测
            anomalies = self.anomaly_detector.detect(metrics)
            
            # 告警
            if anomalies:
                self.alert_manager.send(anomalies)
            
            # 存储
            self.store_metrics(metrics)
            
            time.sleep(60)  # 每分钟检查一次
    
    def collect_metrics(self):
        """
        收集指标
        """
        return {
            # 业务指标
            'GMV': self.get_gmv(),
            'CTR': self.get_ctr(),
            'CVR': self.get_cvr(),
            
            # 系统指标
            'QPS': self.get_qps(),
            'latency_p50': self.get_latency_p50(),
            'latency_p99': self.get_latency_p99(),
            'error_rate': self.get_error_rate(),
            
            # 模型指标
            'prediction_distribution': self.get_prediction_distribution(),
            'feature_coverage': self.get_feature_coverage(),
            
            # 场景指标
            'scene_distribution': self.get_scene_distribution(),
            'scene_ctr': self.get_scene_ctr()
        }

class AnomalyDetector:
    """
    异常检测器
    """
    
    def __init__(self):
        self.baseline = {}
        self.thresholds = {}
    
    def detect(self, metrics):
        """
        检测异常
        """
        anomalies = []
        
        for metric, value in metrics.items():
            if metric not in self.baseline:
                continue
            
            baseline_value = self.baseline[metric]
            threshold = self.thresholds.get(metric, 0.1)
            
            # 相对变化
            relative_change = (value - baseline_value) / baseline_value
            
            if abs(relative_change) > threshold:
                anomalies.append({
                    'metric': metric,
                    'current': value,
                    'baseline': baseline_value,
                    'change': relative_change,
                    'severity': self.compute_severity(relative_change, threshold)
                })
        
        return anomalies
    
    def compute_severity(self, change, threshold):
        """
        计算严重程度
        """
        ratio = abs(change) / threshold
        
        if ratio > 3:
            return 'critical'
        elif ratio > 2:
            return 'high'
        elif ratio > 1.5:
            return 'medium'
        else:
            return 'low'

class AlertManager:
    """
    告警管理器
    """
    
    def __init__(self):
        self.channels = {
            'email': EmailChannel(),
            'sms': SMSChannel(),
            'slack': SlackChannel()
        }
    
    def send(self, anomalies):
        """
        发送告警
        """
        for anomaly in anomalies:
            severity = anomaly['severity']
            
            # 根据严重程度选择通道
            if severity == 'critical':
                self.channels['sms'].send(anomaly)
                self.channels['slack'].send(anomaly)
            elif severity == 'high':
                self.channels['slack'].send(anomaly)
            
            # 邮件总是发送
            self.channels['email'].send(anomaly)
```

---

## 第十一章 业务理解

### Q11.1: 搜索、广告、推荐三个场景的核心差异是什么？

**答案**：

```python
"""
三个场景的核心差异：

1. 用户意图
2. 商业目标
3. 数据特点
4. 评估指标
"""

scene_comparison = {
    'search': {
        'user_intent': {
            'type': '主动',
            'strength': '强',
            'description': '用户有明确需求，主动搜索'
        },
        'business_goal': {
            'primary': '相关性',
            'secondary': '转化',
            'description': '满足用户搜索需求，提供相关结果'
        },
        'data_characteristics': {
            'query': '有明确Query',
            'session': '短会话',
            'conversion_rate': '较高',
            'sample_size': '中等'
        },
        'metrics': {
            'primary': ['NDCG', 'MRR', 'CTR'],
            'secondary': ['GMV', 'CVR'],
            'guardrail': ['零结果率', '搜索时长']
        }
    },
    
    'ad': {
        'user_intent': {
            'type': '被动',
            'strength': '中',
            'description': '用户被广告吸引，有一定兴趣'
        },
        'business_goal': {
            'primary': 'ROI',
            'secondary': '收入',
            'description': '广告主ROI最大化，平台收入最大化'
        },
        'data_characteristics': {
            'query': '无Query',
            'session': '极短',
            'conversion_rate': '较低',
            'sample_size': '较小'
        },
        'metrics': {
            'primary': ['CPM', 'CTR', 'ROI'],
            'secondary': ['GMV', 'CVR'],
            'guardrail': ['PVR', '用户投诉率']
        }
    },
    
    'recommend': {
        'user_intent': {
            'type': '被动',
            'strength': '弱',
            'description': '用户被动浏览，无明确需求'
        },
        'business_goal': {
            'primary': '时长',
            'secondary': 'GMV',
            'description': '提升用户停留时长和消费'
        },
        'data_characteristics': {
            'query': '无Query',
            'session': '长会话',
            'conversion_rate': '中等',
            'sample_size': '最大'
        },
        'metrics': {
            'primary': ['时长', 'CTR', 'GMV'],
            'secondary': ['CVR', '留存'],
            'guardrail': ['跳出率', '负反馈率']
        }
    }
}

"""
联合建模的挑战：

1. 目标冲突
   - 搜索：相关性优先
   - 广告：收入优先
   - 推荐：时长优先

2. 数据不平衡
   - 推荐数据量最大
   - 广告数据量最小

3. 场景耦合
   - 用户在搜索后的行为影响推荐
   - 广告展示影响用户后续行为
"""
```

---

## 第十二章 代码实现

### Q12.1: 请实现一个完整的多场景PLE模型

**答案**：

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional

class ExpertNetwork(nn.Module):
    """专家网络"""
    
    def __init__(self, input_dim, hidden_dim, output_dim, dropout=0.1):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
    
    def forward(self, x):
        return self.network(x)


class GateNetwork(nn.Module):
    """门控网络"""
    
    def __init__(self, input_dim, num_experts):
        super().__init__()
        self.network = nn.Linear(input_dim, num_experts)
    
    def forward(self, x):
        return F.softmax(self.network(x), dim=-1)


class TaskTower(nn.Module):
    """任务塔"""
    
    def __init__(self, input_dim, hidden_dims, output_dim=1):
        super().__init__()
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1)
            ])
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, output_dim))
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)


class SceneGate(nn.Module):
    """场景门控"""
    
    def __init__(self, input_dim, num_scenes):
        super().__init__()
        self.scene_embedding = nn.Embedding(num_scenes, 32)
        self.gate = nn.Sequential(
            nn.Linear(input_dim + 32, 64),
            nn.ReLU(),
            nn.Linear(64, num_scenes),
            nn.Softmax(dim=-1)
        )
    
    def forward(self, x, scene_id):
        scene_emb = self.scene_embedding(scene_id)
        combined = torch.cat([x, scene_emb], dim=-1)
        return self.gate(combined)


class MultiScenePLE(nn.Module):
    """
    多场景PLE模型
    
    特点：
    1. 共享专家 + 场景私有专家
    2. 场景门控网络
    3. 多任务输出
    """
    
    def __init__(
        self,
        input_dim: int,
        num_shared_experts: int = 4,
        num_scene_experts: int = 2,
        expert_dim: int = 256,
        num_scenes: int = 3,
        task_configs: List[Dict] = None
    ):
        super().__init__()
        
        self.num_scenes = num_scenes
        self.scene_names = ['search', 'ad', 'recommend']
        
        # 共享专家
        self.shared_experts = nn.ModuleList([
            ExpertNetwork(input_dim, expert_dim, expert_dim)
            for _ in range(num_shared_experts)
        ])
        
        # 场景私有专家
        self.scene_experts = nn.ModuleDict({
            scene: nn.ModuleList([
                ExpertNetwork(input_dim, expert_dim, expert_dim)
                for _ in range(num_scene_experts)
            ])
            for scene in self.scene_names
        })
        
        # 场景门控
        self.scene_gate = SceneGate(input_dim, num_scenes)
        
        # 任务门控（每个场景独立）
        self.task_gates = nn.ModuleDict({
            scene: GateNetwork(input_dim, num_shared_experts + num_scene_experts)
            for scene in self.scene_names
        })
        
        # 任务塔
        self.task_towers = nn.ModuleDict()
        for config in (task_configs or []):
            self.task_towers[config['name']] = TaskTower(
                expert_dim,
                config.get('hidden_dims', [256, 128]),
                config.get('output_dim', 1)
            )
    
    def forward(self, x, scene_id, tasks=None):
        """
        Args:
            x: 输入特征 [batch_size, input_dim]
            scene_id: 场景ID [batch_size]
            tasks: 需要计算的任务列表
        
        Returns:
            outputs: 各任务预测结果
            gate_weights: 门控权重（用于分析）
        """
        batch_size = x.size(0)
        
        # 1. 计算场景权重
        scene_weights = self.scene_gate(x, scene_id)
        
        # 2. 计算共享专家输出
        shared_outputs = torch.stack(
            [expert(x) for expert in self.shared_experts],
            dim=1
        )  # [B, num_shared, expert_dim]
        
        # 3. 按场景计算
        outputs = {}
        gate_info = {}
        
        for i, scene in enumerate(self.scene_names):
            # 当前场景的样本
            scene_mask = (scene_id == i)
            if scene_mask.sum() == 0:
                continue
            
            scene_x = x[scene_mask]
            
            # 场景私有专家
            private_outputs = torch.stack(
                [expert(scene_x) for expert in self.scene_experts[scene]],
                dim=1
            )  # [B', num_private, expert_dim]
            
            # 拼接所有专家
            all_expert_outputs = torch.cat([
                shared_outputs[scene_mask],
                private_outputs
            ], dim=1)  # [B', total_experts, expert_dim]
            
            # 任务门控
            gate_weights = self.task_gates[scene](scene_x)
            gate_info[scene] = gate_weights
            
            # 加权聚合
            weighted = torch.matmul(
                gate_weights.unsqueeze(1),
                all_expert_outputs
            ).squeeze(1)  # [B', expert_dim]
            
            # 任务塔
            for task_name, tower in self.task_towers.items():
                pred = tower(weighted)
                if task_name not in outputs:
                    outputs[task_name] = torch.zeros(batch_size, 1, device=x.device)
                outputs[task_name][scene_mask] = pred
        
        return {
            'outputs': outputs,
            'scene_weights': scene_weights,
            'gate_info': gate_info
        }


# 使用示例
def example_usage():
    # 模型配置
    task_configs = [
        {'name': 'ctr', 'hidden_dims': [256, 128], 'output_dim': 1},
        {'name': 'cvr', 'hidden_dims': [256, 128], 'output_dim': 1},
        {'name': 'gmv', 'hidden_dims': [256, 128], 'output_dim': 1},
    ]
    
    # 创建模型
    model = MultiScenePLE(
        input_dim=256,
        num_shared_experts=4,
        num_scene_experts=2,
        expert_dim=256,
        num_scenes=3,
        task_configs=task_configs
    )
    
    # 模拟输入
    batch_size = 1024
    x = torch.randn(batch_size, 256)
    scene_id = torch.randint(0, 3, (batch_size,))
    
    # 前向传播
    result = model(x, scene_id)
    
    print("Output shapes:")
    for task, pred in result['outputs'].items():
        print(f"  {task}: {pred.shape}")
    
    print(f"\nScene weights: {result['scene_weights'].shape}")
    
    # 参数统计
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nTotal parameters: {total_params:,}")


if __name__ == "__main__":
    example_usage()
```

---

## 总结

本文档涵盖了多场景联合建模的12个核心领域，共50+道面试题，从数据、模型、训练、推理到上线全链路。

**核心考察点**：

1. **数据层面**：场景平衡、延迟反馈、数据泄露
2. **模型层面**：架构选择、维度设计、梯度冲突
3. **训练层面**：学习率、漂移检测、样本顺序
4. **损失函数**：权重确定、温度参数、校准
5. **特征工程**：序列处理、维度选择、穿越检测
6. **推理服务**：延迟优化、动态路由、缓存策略
7. **性能优化**：显存管理、量化压缩、算子融合
8. **上线测试**：实验设计、熔断机制、效果评估
9. **异常监控**：实时监控、异常检测、告警系统
10. **业务理解**：场景差异、目标冲突、联合建模
11. **代码实现**：完整模型、训练流程、推理服务

**面试建议**：

- 理解原理，不要死记硬背
- 结合实际业务场景回答
- 准备具体的实验数据和案例
- 展示系统思维和工程能力
