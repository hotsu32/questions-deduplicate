#!/usr/bin/env python3
"""
BM25分数分布分析与阈值校准脚本

分析BM25分数的实际分布，为查重提供自适应阈值建议。
"""

import json
import sys
import random
import time
from pathlib import Path
from typing import Dict, Any, List, Tuple
from dataclasses import dataclass
import numpy as np

try:
    import jieba
except ImportError:
    jieba = None

from rank_bm25 import BM25Okapi


@dataclass
class ThresholdRecommendation:
    """阈值推荐结果"""
    high_threshold: float
    low_threshold: float
    score_ratio_high: float
    score_ratio_low: float
    method: str
    confidence: str


class BM25ScoreAnalyzer:
    """BM25分数分布分析器"""

    def __init__(self, k1: float = 1.5, b: float = 0.65):
        self.k1 = k1
        self.b = b
        self.bm25 = None
        self.index_questions = []
        self.tokenized_corpus = []

    def tokenize(self, text: str) -> List[str]:
        """中文分词"""
        if not text:
            return []
        text = text.strip().lower()
        if jieba is not None:
            tokens = list(jieba.cut(text))
        else:
            tokens = text.split()
        return [t for t in tokens if t.strip()]

    def build_index(self, questions: List[Dict[str, Any]]) -> None:
        """构建BM25索引"""
        print(f"构建BM25索引，题目数量: {len(questions)}", flush=True)
        start_time = time.time()

        self.index_questions = questions
        self.tokenized_corpus = []

        for q in questions:
            full_text = f"{q.get('content', '')} {q.get('answer', '')} {q.get('explanation', '')}"
            tokens = self.tokenize(full_text)
            self.tokenized_corpus.append(tokens)

        self.bm25 = BM25Okapi(self.tokenized_corpus, k1=self.k1, b=self.b)

        elapsed = time.time() - start_time
        print(f"索引构建完成，耗时: {elapsed:.2f}秒", flush=True)

    def search(self, query_text: str, top_k: int = 10) -> List[Tuple[int, float]]:
        """搜索相似题目"""
        if self.bm25 is None:
            raise RuntimeError("索引未构建")

        query_tokens = self.tokenize(query_text)
        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)
        indexed_scores = [(i, score) for i, score in enumerate(scores)]
        indexed_scores.sort(key=lambda x: x[1], reverse=True)

        return indexed_scores[:top_k]

    def analyze_distribution(
        self,
        query_questions: List[Dict[str, Any]],
        sample_size: int = 500
    ) -> Dict[str, Any]:
        """
        分析BM25分数分布

        Args:
            query_questions: 查询题目列表
            sample_size: 采样数量

        Returns:
            分布统计信息
        """
        print(f"\n开始分数分布分析，采样 {sample_size} 道题目...", flush=True)
        start_time = time.time()

        # 随机采样
        sample_indices = random.sample(
            range(len(query_questions)),
            min(sample_size, len(query_questions))
        )

        all_scores = []        # 所有top-10分数
        top1_scores = []       # 所有top-1分数
        top2_scores = []       # 所有top-2分数
        score_ratios = []      # top1/top2比例
        score_gaps = []        # top1 - top2差值

        for i, idx in enumerate(sample_indices):
            question = query_questions[idx]
            query_text = f"{question.get('content', '')} {question.get('answer', '')} {question.get('explanation', '')}"

            results = self.search(query_text, top_k=10)

            if results:
                scores = [score for _, score in results]
                all_scores.extend(scores)
                top1_scores.append(scores[0])

                if len(scores) >= 2:
                    top2_scores.append(scores[1])
                    if scores[1] > 0:
                        score_ratios.append(scores[0] / scores[1])
                    score_gaps.append(scores[0] - scores[1])

            if (i + 1) % 100 == 0:
                print(f"\r已分析 {i + 1}/{sample_size} 道题目...", end='', flush=True)

        elapsed = time.time() - start_time
        print(f"\n分析完成，耗时: {elapsed:.2f}秒", flush=True)

        # 计算统计量
        stats = {
            'sample_size': len(sample_indices),
            'total_scores': len(all_scores),

            # 所有分数统计
            'all_scores': {
                'mean': float(np.mean(all_scores)),
                'std': float(np.std(all_scores)),
                'median': float(np.median(all_scores)),
                'min': float(np.min(all_scores)),
                'max': float(np.max(all_scores)),
                'p50': float(np.percentile(all_scores, 50)),
                'p75': float(np.percentile(all_scores, 75)),
                'p90': float(np.percentile(all_scores, 90)),
                'p95': float(np.percentile(all_scores, 95)),
                'p99': float(np.percentile(all_scores, 99)),
            },

            # Top-1分数统计
            'top1_scores': {
                'mean': float(np.mean(top1_scores)),
                'std': float(np.std(top1_scores)),
                'median': float(np.median(top1_scores)),
                'min': float(np.min(top1_scores)),
                'max': float(np.max(top1_scores)),
                'p50': float(np.percentile(top1_scores, 50)),
                'p75': float(np.percentile(top1_scores, 75)),
                'p90': float(np.percentile(top1_scores, 90)),
                'p95': float(np.percentile(top1_scores, 95)),
                'p99': float(np.percentile(top1_scores, 99)),
            },

            # 分数比例统计
            'score_ratios': {
                'mean': float(np.mean(score_ratios)) if score_ratios else 0,
                'std': float(np.std(score_ratios)) if score_ratios else 0,
                'median': float(np.median(score_ratios)) if score_ratios else 0,
                'p75': float(np.percentile(score_ratios, 75)) if score_ratios else 0,
                'p90': float(np.percentile(score_ratios, 90)) if score_ratios else 0,
                'p95': float(np.percentile(score_ratios, 95)) if score_ratios else 0,
            },

            # 分数差值统计
            'score_gaps': {
                'mean': float(np.mean(score_gaps)) if score_gaps else 0,
                'std': float(np.std(score_gaps)) if score_gaps else 0,
                'median': float(np.median(score_gaps)) if score_gaps else 0,
                'p75': float(np.percentile(score_gaps, 75)) if score_gaps else 0,
                'p90': float(np.percentile(score_gaps, 90)) if score_gaps else 0,
                'p95': float(np.percentile(score_gaps, 95)) if score_gaps else 0,
            },

            # 原始数据（用于进一步分析）
            'raw_top1_scores': top1_scores,
            'raw_score_ratios': score_ratios,
        }

        return stats

    def recommend_thresholds(self, stats: Dict[str, Any]) -> Dict[str, ThresholdRecommendation]:
        """
        基于分布统计推荐阈值

        Returns:
            多种方法的阈值推荐
        """
        recommendations = {}

        # 方法1: 百分位法
        recommendations['percentile'] = ThresholdRecommendation(
            high_threshold=stats['top1_scores']['p99'],
            low_threshold=stats['top1_scores']['p95'],
            score_ratio_high=stats['score_ratios']['p95'],
            score_ratio_low=stats['score_ratios']['p90'],
            method='百分位法 (P99/P95)',
            confidence='高'
        )

        # 方法2: 统计法 (mean + N*std)
        mean = stats['top1_scores']['mean']
        std = stats['top1_scores']['std']
        recommendations['statistical'] = ThresholdRecommendation(
            high_threshold=mean + 3 * std,
            low_threshold=mean + 2 * std,
            score_ratio_high=2.5,
            score_ratio_low=1.8,
            method='统计法 (mean + N*std)',
            confidence='中'
        )

        # 方法3: 分数比例法（推荐）
        # 基于分数比例分布的P90/P75作为阈值
        recommendations['ratio_based'] = ThresholdRecommendation(
            high_threshold=stats['top1_scores']['p90'],  # 作为最低分数门槛
            low_threshold=stats['top1_scores']['p75'],
            score_ratio_high=max(2.5, stats['score_ratios']['p90']),
            score_ratio_low=max(1.8, stats['score_ratios']['p75']),
            method='分数比例法 (推荐)',
            confidence='高'
        )

        # 方法4: 混合法（综合考虑）
        # 取各方法的折中值
        recommendations['hybrid'] = ThresholdRecommendation(
            high_threshold=max(
                stats['top1_scores']['p95'],
                mean + 2.5 * std
            ),
            low_threshold=max(
                stats['top1_scores']['p90'],
                mean + 1.5 * std
            ),
            score_ratio_high=2.5,
            score_ratio_low=1.8,
            method='混合法',
            confidence='高'
        )

        return recommendations


def print_analysis_report(stats: Dict[str, Any], recommendations: Dict[str, ThresholdRecommendation]):
    """打印分析报告"""
    print("\n" + "=" * 70)
    print("BM25 分数分布分析报告")
    print("=" * 70)

    print(f"\n采样数量: {stats['sample_size']} 道题目")
    print(f"总分数样本: {stats['total_scores']} 个")

    print("\n--- Top-1 分数分布 ---")
    t1 = stats['top1_scores']
    print(f"  均值: {t1['mean']:.2f}")
    print(f"  标准差: {t1['std']:.2f}")
    print(f"  中位数: {t1['median']:.2f}")
    print(f"  范围: [{t1['min']:.2f}, {t1['max']:.2f}]")
    print(f"  P75: {t1['p75']:.2f}")
    print(f"  P90: {t1['p90']:.2f}")
    print(f"  P95: {t1['p95']:.2f}")
    print(f"  P99: {t1['p99']:.2f}")

    print("\n--- 分数比例 (Top1/Top2) ---")
    sr = stats['score_ratios']
    print(f"  均值: {sr['mean']:.2f}")
    print(f"  中位数: {sr['median']:.2f}")
    print(f"  P75: {sr['p75']:.2f}")
    print(f"  P90: {sr['p90']:.2f}")
    print(f"  P95: {sr['p95']:.2f}")

    print("\n--- 阈值推荐 ---")
    for name, rec in recommendations.items():
        print(f"\n  [{name}] {rec.method} (置信度: {rec.confidence})")
        print(f"    高阈值 (DUPLICATE): {rec.high_threshold:.2f}")
        print(f"    低阈值 (LIKELY_DUPLICATE): {rec.low_threshold:.2f}")
        print(f"    分数比例阈值 (高/低): {rec.score_ratio_high:.2f} / {rec.score_ratio_low:.2f}")

    # 最终推荐
    final = recommendations.get('ratio_based', recommendations.get('hybrid'))
    print("\n" + "=" * 70)
    print("最终推荐配置")
    print("=" * 70)
    print(f"""
使用混合判定法:
  1. 分数比例法（主要）:
     - 若 top1/top2 >= {final.score_ratio_high:.1f} 且 top1 >= {final.low_threshold:.1f} → DUPLICATE
     - 若 top1/top2 >= {final.score_ratio_low:.1f} 且 top1 >= {final.low_threshold * 0.7:.1f} → LIKELY_DUPLICATE

  2. 绝对阈值法（备用）:
     - 若 top1 >= {final.high_threshold:.1f} → DUPLICATE
     - 若 top1 >= {final.low_threshold:.1f} → LIKELY_DUPLICATE
""")

    return final


def main():
    # 配置路径
    base_dir = Path("/Users/Zhuanz/Documents/questionbank_system/question-deduplication-tool")
    data_dir = base_dir / "data" / "processed"

    batch1_file = data_dir / "batch1_index.json"
    batch2_file = data_dir / "batch2_queries.json"

    # 检查文件
    if not batch1_file.exists():
        print(f"错误: 第一批数据文件不存在: {batch1_file}")
        sys.exit(1)

    if not batch2_file.exists():
        print(f"错误: 第二批数据文件不存在: {batch2_file}")
        sys.exit(1)

    print("=" * 70)
    print("BM25 阈值分析工具")
    print("=" * 70)

    # 加载数据
    print("\n加载第一批数据...", flush=True)
    with open(batch1_file, 'r', encoding='utf-8') as f:
        batch1_data = json.load(f)
    batch1_questions = batch1_data.get('questions', [])
    print(f"加载完成，共 {len(batch1_questions)} 道题目")

    print("\n加载第二批数据...", flush=True)
    with open(batch2_file, 'r', encoding='utf-8') as f:
        batch2_data = json.load(f)
    batch2_questions = batch2_data.get('questions', [])
    print(f"加载完成，共 {len(batch2_questions)} 道题目")

    # 只取数学题
    math_questions = [q for q in batch2_questions if q.get('subject') == '数学']
    print(f"数学题数量: {len(math_questions)}")

    # 创建分析器
    analyzer = BM25ScoreAnalyzer(k1=1.5, b=0.65)
    analyzer.build_index(batch1_questions)

    # 分析分数分布
    stats = analyzer.analyze_distribution(math_questions, sample_size=500)

    # 推荐阈值
    recommendations = analyzer.recommend_thresholds(stats)

    # 打印报告
    final_rec = print_analysis_report(stats, recommendations)

    # 保存结果
    results_dir = base_dir / "data" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # 保存统计信息（排除原始数据以减小文件大小）
    stats_to_save = {k: v for k, v in stats.items() if not k.startswith('raw_')}
    stats_to_save['recommendations'] = {
        name: {
            'high_threshold': rec.high_threshold,
            'low_threshold': rec.low_threshold,
            'score_ratio_high': rec.score_ratio_high,
            'score_ratio_low': rec.score_ratio_low,
            'method': rec.method,
            'confidence': rec.confidence
        }
        for name, rec in recommendations.items()
    }
    stats_to_save['final_recommendation'] = {
        'high_threshold': final_rec.high_threshold,
        'low_threshold': final_rec.low_threshold,
        'score_ratio_high': final_rec.score_ratio_high,
        'score_ratio_low': final_rec.score_ratio_low,
    }

    output_file = results_dir / "threshold_analysis.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(stats_to_save, f, ensure_ascii=False, indent=2)

    print(f"\n分析结果已保存到: {output_file}")


if __name__ == "__main__":
    main()
