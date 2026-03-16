"""
多场景联合建模评估模块
Evaluation Module for Multi-Scene Joint Modeling

包含:
- 多任务评估指标
- A/B实验分析
- 因果推断
- 负迁移检测
"""

import numpy as np
import torch
from typing import Dict, List, Optional, Tuple
from collections import defaultdict
from sklearn.metrics import (
    roc_auc_score, log_loss, ndcg_score,
    mean_squared_error, mean_absolute_error
)
import scipy.stats as stats


class MultiSceneEvaluator:
    """
    多场景评估器
    
    支持场景级和全局级评估
    """
    
    def __init__(
        self,
        scene_names: List[str] = ["search", "ad", "recommend"],
        task_names: List[str] = ["ctr", "cvr", "gmv", "duration"]
    ):
        """
        Args:
            scene_names: 场景名称列表
            task_names: 任务名称列表
        """
        self.scene_names = scene_names
        self.task_names = task_names
        
        # 评估结果存储
        self.predictions = defaultdict(lambda: defaultdict(list))
        self.targets = defaultdict(lambda: defaultdict(list))
        self.scene_ids = []
    
    def add_batch(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        scene_ids: torch.Tensor
    ):
        """
        添加一个批次的数据
        
        Args:
            predictions: 各任务预测值
            targets: 各任务目标值
            scene_ids: 场景ID
        """
        scene_ids = scene_ids.cpu().numpy()
        
        for task in self.task_names:
            if task in predictions:
                pred = predictions[task].cpu().numpy()
                target = targets[task].cpu().numpy()
                
                self.predictions["all"][task].extend(pred.tolist())
                self.targets["all"][task].extend(target.tolist())
                
                # 按场景分组
                for i, scene_id in enumerate(scene_ids):
                    scene_name = self.scene_names[scene_id]
                    self.predictions[scene_name][task].append(pred[i])
                    self.targets[scene_name][task].append(target[i])
    
    def compute_auc(
        self,
        predictions: np.ndarray,
        targets: np.ndarray
    ) -> float:
        """计算AUC"""
        try:
            return roc_auc_score(targets, predictions)
        except:
            return 0.5
    
    def compute_logloss(
        self,
        predictions: np.ndarray,
        targets: np.ndarray
    ) -> float:
        """计算LogLoss"""
        # 转换为概率
        probs = 1 / (1 + np.exp(-predictions))
        probs = np.clip(probs, 1e-8, 1 - 1e-8)
        return log_loss(targets, probs)
    
    def compute_gauc(
        self,
        predictions: np.ndarray,
        targets: np.ndarray,
        group_ids: np.ndarray
    ) -> float:
        """
        计算GAUC (Group AUC)
        
        按用户分组计算AUC后加权平均
        """
        unique_groups = np.unique(group_ids)
        weighted_auc = 0.0
        total_weight = 0.0
        
        for group_id in unique_groups:
            mask = group_ids == group_id
            group_pred = predictions[mask]
            group_target = targets[mask]
            
            # 需要正负样本都有
            if len(np.unique(group_target)) > 1:
                try:
                    auc = roc_auc_score(group_target, group_pred)
                    weight = len(group_pred)
                    weighted_auc += auc * weight
                    total_weight += weight
                except:
                    pass
        
        return weighted_auc / total_weight if total_weight > 0 else 0.5
    
    def compute_ndcg(
        self,
        predictions: np.ndarray,
        targets: np.ndarray,
        k: int = 10
    ) -> float:
        """计算NDCG@k"""
        try:
            return ndcg_score([targets], [predictions], k=k)
        except:
            return 0.0
    
    def compute_ece(
        self,
        predictions: np.ndarray,
        targets: np.ndarray,
        num_bins: int = 20
    ) -> float:
        """
        计算Expected Calibration Error
        
        用于评估pCTR/pCVR校准程度
        """
        probs = 1 / (1 + np.exp(-predictions))
        
        bin_boundaries = np.linspace(0, 1, num_bins + 1)
        ece = 0.0
        
        for i in range(num_bins):
            in_bin = (probs > bin_boundaries[i]) & (probs <= bin_boundaries[i + 1])
            prop_in_bin = in_bin.mean()
            
            if prop_in_bin > 0:
                accuracy_in_bin = targets[in_bin].mean()
                avg_confidence_in_bin = probs[in_bin].mean()
                ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
        
        return ece
    
    def evaluate(self) -> Dict[str, Dict[str, float]]:
        """
        执行完整评估
        
        Returns:
            results: 各场景各任务的评估结果
        """
        results = {}
        
        # 全局评估
        results["all"] = self._evaluate_scene("all")
        
        # 各场景评估
        for scene in self.scene_names:
            results[scene] = self._evaluate_scene(scene)
        
        # 计算跨场景GAP
        aucs = [results[s]["ctr_auc"] for s in self.scene_names if "ctr_auc" in results[s]]
        if aucs:
            results["cross_scene_gap"] = max(aucs) - min(aucs)
        
        return results
    
    def _evaluate_scene(self, scene: str) -> Dict[str, float]:
        """评估单个场景"""
        metrics = {}
        
        for task in self.task_names:
            if task not in self.predictions[scene]:
                continue
            
            pred = np.array(self.predictions[scene][task])
            target = np.array(self.targets[scene][task])
            
            if len(pred) == 0:
                continue
            
            # 二分类任务
            if task in ["ctr", "cvr"]:
                metrics[f"{task}_auc"] = self.compute_auc(pred, target)
                metrics[f"{task}_logloss"] = self.compute_logloss(pred, target)
                metrics[f"{task}_ece"] = self.compute_ece(pred, target)
            
            # 回归任务
            elif task in ["gmv", "duration"]:
                metrics[f"{task}_mse"] = mean_squared_error(target, pred)
                metrics[f"{task}_mae"] = mean_absolute_error(target, pred)
        
        return metrics
    
    def reset(self):
        """重置评估器"""
        self.predictions = defaultdict(lambda: defaultdict(list))
        self.targets = defaultdict(lambda: defaultdict(list))
        self.scene_ids = []


class ABTestingAnalyzer:
    """
    A/B实验分析器
    
    支持:
    - 分层实验分析
    - 显著性检验
    - 方差缩减 (CUPED)
    """
    
    def __init__(
        self,
        significance_level: float = 0.05,
        min_detectable_effect: float = 0.0005
    ):
        """
        Args:
            significance_level: 显著性水平
            min_detectable_effect: 最小可检测效应
        """
        self.significance_level = significance_level
        self.min_detectable_effect = min_detectable_effect
    
    def compute_relative_lift(
        self,
        treatment: np.ndarray,
        control: np.ndarray
    ) -> Tuple[float, float, float]:
        """
        计算相对提升
        
        Args:
            treatment: 实验组指标
            control: 对照组指标
        
        Returns:
            lift: 相对提升
            ci_lower: 置信区间下限
            ci_upper: 置信区间上限
        """
        treatment_mean = treatment.mean()
        control_mean = control.mean()
        
        lift = (treatment_mean - control_mean) / control_mean
        
        # 计算标准误
        n_t = len(treatment)
        n_c = len(control)
        se = np.sqrt(treatment.var() / n_t + control.var() / n_c)
        
        # 置信区间
        z = stats.norm.ppf(1 - self.significance_level / 2)
        ci_lower = lift - z * se / control_mean
        ci_upper = lift + z * se / control_mean
        
        return lift, ci_lower, ci_upper
    
    def t_test(
        self,
        treatment: np.ndarray,
        control: np.ndarray
    ) -> Tuple[float, float]:
        """
        t检验
        
        Returns:
            t_stat: t统计量
            p_value: p值
        """
        t_stat, p_value = stats.ttest_ind(treatment, control)
        return t_stat, p_value
    
    def cuped(
        self,
        treatment: np.ndarray,
        control: np.ndarray,
        treatment_pre: np.ndarray,
        control_pre: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        CUPED方差缩减
        
        Args:
            treatment: 实验组指标
            control: 对照组指标
            treatment_pre: 实验组实验前指标
            control_pre: 对照组实验前指标
        
        Returns:
            treatment_adjusted: 调整后的实验组指标
            control_adjusted: 调整后的对照组指标
        """
        # 计算协方差
        all_pre = np.concatenate([treatment_pre, control_pre])
        all_post = np.concatenate([treatment, control])
        
        cov = np.cov(all_pre, all_post)[0, 1]
        var_pre = all_pre.var()
        
        theta = cov / var_pre
        
        # 调整
        treatment_adjusted = treatment - theta * (treatment_pre - treatment_pre.mean())
        control_adjusted = control - theta * (control_pre - control_pre.mean())
        
        return treatment_adjusted, control_adjusted
    
    def analyze_experiment(
        self,
        treatment_data: Dict[str, np.ndarray],
        control_data: Dict[str, np.ndarray],
        pre_data: Optional[Dict[str, np.ndarray]] = None
    ) -> Dict:
        """
        分析A/B实验
        
        Args:
            treatment_data: 实验组数据
            control_data: 对照组数据
            pre_data: 实验前数据（用于CUPED）
        
        Returns:
            results: 分析结果
        """
        results = {}
        
        for metric in treatment_data:
            treatment = treatment_data[metric]
            control = control_data[metric]
            
            # 基础统计
            results[metric] = {
                "treatment_mean": treatment.mean(),
                "control_mean": control.mean(),
                "treatment_std": treatment.std(),
                "control_std": control.std(),
                "treatment_size": len(treatment),
                "control_size": len(control)
            }
            
            # 相对提升
            lift, ci_lower, ci_upper = self.compute_relative_lift(treatment, control)
            results[metric]["lift"] = lift
            results[metric]["ci_lower"] = ci_lower
            results[metric]["ci_upper"] = ci_upper
            
            # 显著性检验
            t_stat, p_value = self.t_test(treatment, control)
            results[metric]["t_stat"] = t_stat
            results[metric]["p_value"] = p_value
            results[metric]["significant"] = p_value < self.significance_level
            
            # CUPED（如果有实验前数据）
            if pre_data and f"{metric}_pre" in pre_data:
                treatment_adj, control_adj = self.cuped(
                    treatment, control,
                    pre_data[f"{metric}_pre"][:len(treatment)],
                    pre_data[f"{metric}_pre"][len(treatment):]
                )
                lift_adj, _, _ = self.compute_relative_lift(treatment_adj, control_adj)
                results[metric]["lift_cuped"] = lift_adj
        
        return results


class NegativeTransferDetector:
    """
    负迁移检测器
    
    评估新增场景对旧场景的影响
    """
    
    def __init__(
        self,
        threshold: float = 0.02,
        observation_window: int = 6  # hours
    ):
        """
        Args:
            threshold: 负迁移阈值
            observation_window: 观察窗口
        """
        self.threshold = threshold
        self.observation_window = observation_window
    
    def compute_did(
        self,
        old_scene_treatment_before: np.ndarray,
        old_scene_treatment_after: np.ndarray,
        old_scene_control_before: np.ndarray,
        old_scene_control_after: np.ndarray
    ) -> Tuple[float, float]:
        """
        双重差分 (Difference-in-Differences)
        
        Args:
            old_scene_treatment_before: 实验组旧场景实验前指标
            old_scene_treatment_after: 实验组旧场景实验后指标
            old_scene_control_before: 对照组旧场景实验前指标
            old_scene_control_after: 对照组旧场景实验后指标
        
        Returns:
            did_effect: DID效应
            p_value: p值
        """
        # 计算差分
        treatment_diff = old_scene_treatment_after.mean() - old_scene_treatment_before.mean()
        control_diff = old_scene_control_after.mean() - old_scene_control_before.mean()
        
        # DID效应
        did_effect = treatment_diff - control_diff
        
        # 显著性检验
        # 使用线性回归进行DID估计
        n_t = len(old_scene_treatment_before)
        n_c = len(old_scene_control_before)
        
        y = np.concatenate([
            old_scene_treatment_before,
            old_scene_treatment_after,
            old_scene_control_before,
            old_scene_control_after
        ])
        
        # 构建设计矩阵
        treatment_dummy = np.concatenate([
            np.ones(n_t), np.ones(n_t),
            np.zeros(n_c), np.zeros(n_c)
        ])
        post_dummy = np.concatenate([
            np.zeros(n_t), np.ones(n_t),
            np.zeros(n_c), np.ones(n_c)
        ])
        interaction = treatment_dummy * post_dummy
        
        X = np.column_stack([np.ones(len(y)), treatment_dummy, post_dummy, interaction])
        
        # OLS估计
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        did_effect = beta[3]  # 交互项系数
        
        # 计算标准误
        y_pred = X @ beta
        residuals = y - y_pred
        mse = np.sum(residuals ** 2) / (len(y) - 4)
        var_beta = mse * np.linalg.inv(X.T @ X)
        se = np.sqrt(var_beta[3, 3])
        
        # t检验
        t_stat = did_effect / se
        p_value = 2 * (1 - stats.t.cdf(abs(t_stat), len(y) - 4))
        
        return did_effect, p_value
    
    def detect_negative_transfer(
        self,
        old_scene_metrics: Dict[str, float],
        baseline_metrics: Dict[str, float]
    ) -> Tuple[bool, Dict[str, float]]:
        """
        检测负迁移
        
        Args:
            old_scene_metrics: 旧场景当前指标
            baseline_metrics: 旧场景基线指标
        
        Returns:
            has_negative_transfer: 是否存在负迁移
            transfer_scores: 各指标迁移得分
        """
        transfer_scores = {}
        has_negative_transfer = False
        
        for metric, current_value in old_scene_metrics.items():
            if metric in baseline_metrics:
                baseline_value = baseline_metrics[metric]
                relative_change = (current_value - baseline_value) / baseline_value
                
                transfer_scores[metric] = relative_change
                
                if relative_change < -self.threshold:
                    has_negative_transfer = True
        
        return has_negative_transfer, transfer_scores


class CausalInferenceAnalyzer:
    """
    因果推断分析器
    
    用于多场景指标分解
    """
    
    def __init__(self):
        pass
    
    def compute_cate(
        self,
        treatment_effect: np.ndarray,
        features: np.ndarray
    ) -> np.ndarray:
        """
        计算条件平均处理效应 (CATE)
        
        Args:
            treatment_effect: 处理效应
            features: 特征
        
        Returns:
            cate: CATE估计
        """
        # 简单实现：按特征分箱计算
        # 实际应用中可使用因果森林等方法
        n_bins = 10
        feature_values = features[:, 0]  # 使用第一个特征
        
        bin_edges = np.percentile(feature_values, np.linspace(0, 100, n_bins + 1))
        
        cate = np.zeros_like(treatment_effect)
        
        for i in range(n_bins):
            mask = (feature_values >= bin_edges[i]) & (feature_values < bin_edges[i + 1])
            if mask.sum() > 0:
                cate[mask] = treatment_effect[mask].mean()
        
        return cate
    
    def decompose_gmv(
        self,
        exposures: Dict[str, np.ndarray],
        ctrs: Dict[str, np.ndarray],
        cvrs: Dict[str, np.ndarray],
        prices: Dict[str, np.ndarray]
    ) -> Dict[str, float]:
        """
        分解GMV
        
        GMV = Σ(曝光量 × CTR × CVR × 客单价)
        
        Args:
            exposures: 各场景曝光量
            ctrs: 各场景CTR
            cvrs: 各场景CVR
            prices: 各场景客单价
        
        Returns:
            decomposition: GMV分解结果
        """
        decomposition = {}
        total_gmv = 0.0
        
        for scene in exposures:
            scene_gmv = (
                exposures[scene].sum() *
                ctrs[scene].mean() *
                cvrs[scene].mean() *
                prices[scene].mean()
            )
            decomposition[f"{scene}_gmv"] = scene_gmv
            total_gmv += scene_gmv
        
        decomposition["total_gmv"] = total_gmv
        
        # 各场景贡献占比
        for scene in exposures:
            decomposition[f"{scene}_contribution"] = (
                decomposition[f"{scene}_gmv"] / total_gmv
            )
        
        return decomposition
