#!/usr/bin/env python3
"""
语义相似度分布分析脚本

使用Sentence-BERT分析相似度分布，为查重提供阈值建议。
余弦相似度范围为0-1，更易理解和设置阈值。
"""

import json
import sys
import random
import os
import time
from pathlib import Path
from typing import Dict, Any, List, Tuple
from dataclasses import dataclass
import numpy as np

try:
    from sentence_transformers import SentenceTransformer
    import faiss
except ImportError as e:
    print(f"缺少依赖: {e}")
    print("请安装: pip install sentence-transformers faiss-cpu")
    sys.exit(1)


@dataclass
class ThresholdRecommendation:
    """阈值推荐结果"""
    high_threshold: float
    low_threshold: float
    method: str
    confidence: str


class SemanticScoreAnalyzer:
    """语义相似度分布分析器"""

    def __init__(self, model_name: str = 'BAAI/bge-m3'):
        print(f"加载模型: {model_name}", flush=True)
        start_time = time.time()
        
        # 设置环境变量以解决PyTorch 2.6加载问题
        os.environ['TORCH_LOAD_WEIGHTS_ONLY'] = 'False'
        os.environ['SAFETENSORS_FAST_GPU'] = '1'
        
        # 检查是否设置了Hugging Face镜像源
        hf_mirror = os.environ.get('HF_MIRROR', '')
        if hf_mirror:
            print(f"使用Hugging Face镜像源: {hf_mirror}")
            # 设置transformers库的镜像源
            os.environ['HF_ENDPOINT'] = hf_mirror

        self.model = SentenceTransformer(model_name, trust_remote_code=True)
        elapsed = time.time() - start_time
        print(f"模型加载完成，耗时: {elapsed:.2f}秒", flush=True)

        self.index = None
        self.index_questions = []

    def build_index(self, questions: List[Dict[str, Any]]) -> None:
        """构建FAISS向量索引"""
        print(f"\n构建向量索引，题目数量: {len(questions)}", flush=True)
        start_time = time.time()

        self.index_questions = questions

        # 提取文本
        texts = []
        for q in questions:
            full_text = f"{q.get('content', '')} {q.get('answer', '')} {q.get('explanation', '')}"
            texts.append(full_text)

        # 生成向量
        print("生成向量嵌入...", flush=True)
        embeddings = self.model.encode(
            texts,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True  # 归一化后内积等于余弦相似度
        )

        # 构建FAISS索引
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)  # 内积索引
        self.index.add(embeddings.astype(np.float32))

        elapsed = time.time() - start_time
        print(f"索引构建完成，耗时: {elapsed:.2f}秒", flush=True)
        print(f"向量维度: {dimension}", flush=True)

    def search(self, query_text: str, top_k: int = 10) -> List[Tuple[int, float]]:
        """搜索相似题目"""
        if self.index is None:
            raise RuntimeError("索引未构建")

        query_embedding = self.model.encode(
            [query_text],
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        scores, indices = self.index.search(query_embedding.astype(np.float32), top_k)

        return [(int(idx), float(score)) for idx, score in zip(indices[0], scores[0])]

    def analyze_distribution(
        self,
        query_questions: List[Dict[str, Any]],
        sample_size: int = 500
    ) -> Dict[str, Any]:
        """
        分析语义相似度分布

        Args:
            query_questions: 查询题目列表
            sample_size: 采样数量

        Returns:
            分布统计信息
        """
        print(f"\n开始相似度分布分析，采样 {sample_size} 道题目...", flush=True)
        start_time = time.time()

        # 随机采样
        sample_indices = random.sample(
            range(len(query_questions)),
            min(sample_size, len(query_questions))
        )

        all_scores = []        # 所有top-10分数
        top1_scores = []       # 所有top-1分数
        top2_scores = []       # 所有top-2分数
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
                    score_gaps.append(scores[0] - scores[1])

            if (i + 1) % 50 == 0:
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

            # 分数差值统计
            'score_gaps': {
                'mean': float(np.mean(score_gaps)) if score_gaps else 0,
                'std': float(np.std(score_gaps)) if score_gaps else 0,
                'median': float(np.median(score_gaps)) if score_gaps else 0,
                'p75': float(np.percentile(score_gaps, 75)) if score_gaps else 0,
                'p90': float(np.percentile(score_gaps, 90)) if score_gaps else 0,
                'p95': float(np.percentile(score_gaps, 95)) if score_gaps else 0,
            },

            # 分数分布（用于判断阈值）
            'score_distribution': {
                '0.95-1.00': sum(1 for s in top1_scores if s >= 0.95) / len(top1_scores) * 100,
                '0.90-0.95': sum(1 for s in top1_scores if 0.90 <= s < 0.95) / len(top1_scores) * 100,
                '0.85-0.90': sum(1 for s in top1_scores if 0.85 <= s < 0.90) / len(top1_scores) * 100,
                '0.80-0.85': sum(1 for s in top1_scores if 0.80 <= s < 0.85) / len(top1_scores) * 100,
                '0.75-0.80': sum(1 for s in top1_scores if 0.75 <= s < 0.80) / len(top1_scores) * 100,
                '<0.75': sum(1 for s in top1_scores if s < 0.75) / len(top1_scores) * 100,
            },

            # 原始数据（用于进一步分析）
            'raw_top1_scores': top1_scores,
        }

        return stats

    def recommend_thresholds(self, stats: Dict[str, Any]) -> Dict[str, ThresholdRecommendation]:
        """
        基于分布统计推荐阈值

        Returns:
            多种方法的阈值推荐
        """
        recommendations = {}

        # 方法1: 固定阈值法（推荐）
        # 语义相似度有明确的物理含义，可使用固定阈值
        recommendations['fixed'] = ThresholdRecommendation(
            high_threshold=0.92,
            low_threshold=0.85,
            method='固定阈值法 (推荐)',
            confidence='高'
        )

        # 方法2: 百分位法
        # 基于实际分布设置阈值
        recommendations['percentile'] = ThresholdRecommendation(
            high_threshold=stats['top1_scores']['p99'],
            low_threshold=stats['top1_scores']['p95'],
            method='百分位法 (P99/P95)',
            confidence='中'
        )

        # 方法3: 统计法 (mean + N*std)
        mean = stats['top1_scores']['mean']
        std = stats['top1_scores']['std']
        recommendations['statistical'] = ThresholdRecommendation(
            high_threshold=min(0.98, mean + 2 * std),
            low_threshold=min(0.95, mean + 1.5 * std),
            method='统计法 (mean + N*std)',
            confidence='中'
        )

        # 方法4: 保守法（严格阈值，减少误判）
        recommendations['conservative'] = ThresholdRecommendation(
            high_threshold=0.95,
            low_threshold=0.90,
            method='保守法 (高精确率)',
            confidence='高'
        )

        return recommendations


def print_analysis_report(stats: Dict[str, Any], recommendations: Dict[str, ThresholdRecommendation]):
    """打印分析报告"""
    print("\n" + "=" * 70)
    print("语义相似度分布分析报告")
    print("=" * 70)

    print(f"\n采样数量: {stats['sample_size']} 道题目")
    print(f"总分数样本: {stats['total_scores']} 个")

    print("\n--- Top-1 相似度分布 ---")
    t1 = stats['top1_scores']
    print(f"  均值: {t1['mean']:.4f}")
    print(f"  标准差: {t1['std']:.4f}")
    print(f"  中位数: {t1['median']:.4f}")
    print(f"  范围: [{t1['min']:.4f}, {t1['max']:.4f}]")
    print(f"  P75: {t1['p75']:.4f}")
    print(f"  P90: {t1['p90']:.4f}")
    print(f"  P95: {t1['p95']:.4f}")
    print(f"  P99: {t1['p99']:.4f}")

    print("\n--- 相似度区间分布 ---")
    dist = stats['score_distribution']
    for range_name, percentage in dist.items():
        bar = '█' * int(percentage / 2)
        print(f"  {range_name}: {percentage:5.1f}% {bar}")

    print("\n--- 阈值推荐 ---")
    for name, rec in recommendations.items():
        print(f"\n  [{name}] {rec.method} (置信度: {rec.confidence})")
        print(f"    高阈值 (DUPLICATE): >= {rec.high_threshold:.2f}")
        print(f"    低阈值 (LIKELY_DUPLICATE): >= {rec.low_threshold:.2f}")

    # 最终推荐
    final = recommendations.get('fixed')
    print("\n" + "=" * 70)
    print("最终推荐配置")
    print("=" * 70)
    print(f"""
使用固定阈值法（语义相似度范围0-1，物理含义明确）:

  判定规则:
    - 相似度 >= {final.high_threshold:.2f} → DUPLICATE（高置信度重复）
    - 相似度 >= {final.low_threshold:.2f} → LIKELY_DUPLICATE（可能重复，需人工复核）
    - 相似度 <  {final.low_threshold:.2f} → UNIQUE（唯一）

  说明:
    - 0.92+ 表示两道题目在语义上高度相似
    - 0.85-0.92 表示存在相似性，建议人工确认
    - <0.85 表示差异较大，可认为是不同题目
""")

    return final


def main():
    # 配置路径（使用相对路径，基于脚本位置）
    script_dir = Path(__file__).resolve().parent
    base_dir = script_dir.parent.parent  # question-deduplication-tool/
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
    print("语义相似度阈值分析工具")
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
    analyzer = SemanticScoreAnalyzer(model_name='BAAI/bge-m3')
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
            'method': rec.method,
            'confidence': rec.confidence
        }
        for name, rec in recommendations.items()
    }
    stats_to_save['final_recommendation'] = {
        'high_threshold': final_rec.high_threshold,
        'low_threshold': final_rec.low_threshold,
    }

    output_file = results_dir / "semantic_threshold_analysis.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(stats_to_save, f, ensure_ascii=False, indent=2)

    print(f"\n分析结果已保存到: {output_file}")


if __name__ == "__main__":
    main()
