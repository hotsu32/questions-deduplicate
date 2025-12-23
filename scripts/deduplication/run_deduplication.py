#!/usr/bin/env python3
"""
试题查重主脚本

使用BM25算法对第二批待入库题目进行查重，与第一批已入库题目比对。
只有数学题才需要查重，其他学科直接保留。
"""

import json
import sys
import csv
import time
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
from dataclasses import dataclass, field, asdict
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    import jieba
except ImportError:
    jieba = None

from rank_bm25 import BM25Okapi

# 添加项目路径
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))


@dataclass
class DuplicateMatch:
    """重复匹配结果"""
    query_id: str
    query_content: str
    match_id: str
    match_content: str
    score: float
    decision: str  # DUPLICATE, LIKELY_DUPLICATE, UNIQUE


@dataclass
class DeduplicationResult:
    """查重结果汇总"""
    total_batch2: int = 0
    total_math: int = 0
    total_non_math: int = 0
    duplicates: int = 0
    likely_duplicates: int = 0
    unique: int = 0
    duplicate_list: List[DuplicateMatch] = field(default_factory=list)
    likely_duplicate_list: List[DuplicateMatch] = field(default_factory=list)
    unique_ids: List[str] = field(default_factory=list)
    non_math_ids: List[str] = field(default_factory=list)


class SimpleBM25Deduplicator:
    """简化的BM25查重器"""

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.65,
        high_threshold: float = 1500.0,  # 基于P99校准
        low_threshold: float = 1000.0    # 基于P95校准
    ):
        self.k1 = k1
        self.b = b
        self.high_threshold = high_threshold  # 高置信度重复阈值
        self.low_threshold = low_threshold    # 可能重复阈值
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
        print(f"构建BM25索引，题目数量: {len(questions)}")
        start_time = time.time()

        self.index_questions = questions
        self.tokenized_corpus = []

        for q in questions:
            # 组合内容、答案和解析
            full_text = f"{q.get('content', '')} {q.get('answer', '')} {q.get('explanation', '')}"
            tokens = self.tokenize(full_text)
            self.tokenized_corpus.append(tokens)

        # 创建BM25模型
        self.bm25 = BM25Okapi(self.tokenized_corpus, k1=self.k1, b=self.b)

        elapsed = time.time() - start_time
        print(f"索引构建完成，耗时: {elapsed:.2f}秒")

    def search(self, query_text: str, top_k: int = 5) -> List[Tuple[int, float]]:
        """搜索相似题目"""
        if self.bm25 is None:
            raise RuntimeError("索引未构建")

        query_tokens = self.tokenize(query_text)
        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)

        # 获取top_k个最高分
        indexed_scores = [(i, score) for i, score in enumerate(scores)]
        indexed_scores.sort(key=lambda x: x[1], reverse=True)

        return indexed_scores[:top_k]

    def check_duplicate(self, question: Dict[str, Any]) -> Tuple[str, Optional[DuplicateMatch]]:
        """
        检查单个题目是否重复

        Returns:
            (decision, match_info)
            decision: 'DUPLICATE', 'LIKELY_DUPLICATE', 'UNIQUE'
            match_info: 匹配信息（如果有）
        """
        # 组合查询文本
        query_text = f"{question.get('content', '')} {question.get('answer', '')} {question.get('explanation', '')}"

        # 搜索相似题目
        results = self.search(query_text, top_k=3)

        if not results:
            return 'UNIQUE', None

        top_idx, top_score = results[0]

        if top_score > self.high_threshold:
            decision = 'DUPLICATE'
        elif top_score > self.low_threshold:
            decision = 'LIKELY_DUPLICATE'
        else:
            decision = 'UNIQUE'

        if decision != 'UNIQUE':
            match_q = self.index_questions[top_idx]
            match_info = DuplicateMatch(
                query_id=question.get('id', ''),
                query_content=question.get('content', '')[:200],
                match_id=match_q.get('id', ''),
                match_content=match_q.get('content', '')[:200],
                score=top_score,
                decision=decision
            )
            return decision, match_info

        return 'UNIQUE', None


def load_batch1(file_path: str) -> List[Dict[str, Any]]:
    """加载第一批数据"""
    print(f"加载第一批数据: {file_path}")
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    questions = data.get('questions', [])
    print(f"加载完成，共 {len(questions)} 道题目")
    return questions


def load_batch2(file_path: str) -> List[Dict[str, Any]]:
    """加载第二批数据"""
    print(f"加载第二批数据: {file_path}")
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    questions = data.get('questions', [])
    print(f"加载完成，共 {len(questions)} 道题目")
    return questions


def run_deduplication(
    batch1_file: str,
    batch2_file: str,
    output_dir: str,
    high_threshold: float = 15.0,
    low_threshold: float = 10.0
) -> DeduplicationResult:
    """
    运行查重流程

    Args:
        batch1_file: 第一批数据文件路径
        batch2_file: 第二批数据文件路径
        output_dir: 输出目录
        high_threshold: 高置信度重复阈值
        low_threshold: 可能重复阈值

    Returns:
        查重结果
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 加载数据
    batch1_questions = load_batch1(batch1_file)
    batch2_questions = load_batch2(batch2_file)

    # 初始化结果
    result = DeduplicationResult()
    result.total_batch2 = len(batch2_questions)

    # 分离数学题和非数学题
    math_questions = []
    non_math_questions = []

    for q in batch2_questions:
        if q.get('subject') == '数学':
            math_questions.append(q)
        else:
            non_math_questions.append(q)
            result.non_math_ids.append(q.get('id', ''))

    result.total_math = len(math_questions)
    result.total_non_math = len(non_math_questions)

    print(f"\n题目分类:")
    print(f"  - 数学题（需查重）: {result.total_math}")
    print(f"  - 其他学科（直接保留）: {result.total_non_math}")

    # 构建索引
    deduplicator = SimpleBM25Deduplicator(
        high_threshold=high_threshold,
        low_threshold=low_threshold
    )
    deduplicator.build_index(batch1_questions)

    # 执行查重
    print(f"\n开始查重...", flush=True)
    start_time = time.time()

    for i, question in enumerate(math_questions):
        decision, match_info = deduplicator.check_duplicate(question)

        if decision == 'DUPLICATE':
            result.duplicates += 1
            result.duplicate_list.append(match_info)
        elif decision == 'LIKELY_DUPLICATE':
            result.likely_duplicates += 1
            result.likely_duplicate_list.append(match_info)
        else:
            result.unique += 1
            result.unique_ids.append(question.get('id', ''))

        # 每100道题显示进度，使用flush确保实时输出
        if (i + 1) % 100 == 0:
            elapsed = time.time() - start_time
            speed = (i + 1) / elapsed
            remaining = (result.total_math - i - 1) / speed if speed > 0 else 0
            print(f"\r进度: {i + 1}/{result.total_math} ({100*(i+1)/result.total_math:.1f}%) | "
                  f"重复: {result.duplicates} | 可能重复: {result.likely_duplicates} | 唯一: {result.unique} | "
                  f"速度: {speed:.1f}题/秒 | 剩余: {remaining:.0f}秒", end='', flush=True)

    elapsed = time.time() - start_time
    print(f"\n查重完成，耗时: {elapsed:.2f}秒")

    return result


def save_results(
    result: DeduplicationResult,
    batch2_questions: List[Dict[str, Any]],
    output_dir: str
):
    """保存查重结果"""
    output_dir = Path(output_dir)

    # 1. 保存重复题目清单 (CSV)
    duplicate_file = output_dir / "duplicate_list.csv"
    with open(duplicate_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['query_id', 'query_content', 'match_id', 'match_content', 'score', 'decision'])
        for m in result.duplicate_list:
            writer.writerow([m.query_id, m.query_content, m.match_id, m.match_content, f"{m.score:.2f}", m.decision])
        for m in result.likely_duplicate_list:
            writer.writerow([m.query_id, m.query_content, m.match_id, m.match_content, f"{m.score:.2f}", m.decision])

    print(f"重复清单已保存: {duplicate_file}")

    # 2. 保存可疑题目清单 (CSV) - 仅包含 LIKELY_DUPLICATE
    suspicious_file = output_dir / "suspicious_list.csv"
    with open(suspicious_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['query_id', 'query_content', 'match_id', 'match_content', 'score', 'decision'])
        for m in result.likely_duplicate_list:
            writer.writerow([m.query_id, m.query_content, m.match_id, m.match_content, f"{m.score:.2f}", m.decision])

    print(f"可疑清单已保存: {suspicious_file}")

    # 3. 保存去重后的题目ID列表
    # 唯一的数学题 + 所有非数学题
    unique_ids = set(result.unique_ids) | set(result.non_math_ids)

    # 4. 保存去重后的完整题目数据
    unique_questions = [q for q in batch2_questions if q.get('id') in unique_ids]

    unique_file = output_dir / "unique_questions.json"
    with open(unique_file, 'w', encoding='utf-8') as f:
        json.dump({
            "metadata": {
                "source": "第二批入库（去重后）",
                "processed_at": datetime.now().isoformat(),
                "original_count": result.total_batch2,
                "after_dedup_count": len(unique_questions),
                "removed_count": result.duplicates + result.likely_duplicates
            },
            "questions": unique_questions
        }, f, ensure_ascii=False, indent=2)

    print(f"去重后题目已保存: {unique_file} ({len(unique_questions)} 道)")

    # 5. 保存完整报告 (JSON)
    report = {
        "metadata": {
            "run_timestamp": datetime.now().isoformat(),
            "high_threshold": 1500.0,
            "low_threshold": 1000.0
        },
        "summary": {
            "total_batch2": result.total_batch2,
            "total_math": result.total_math,
            "total_non_math": result.total_non_math,
            "duplicates": result.duplicates,
            "likely_duplicates": result.likely_duplicates,
            "unique_math": result.unique,
            "final_unique_count": len(unique_questions)
        },
        "duplicate_ids": [m.query_id for m in result.duplicate_list],
        "likely_duplicate_ids": [m.query_id for m in result.likely_duplicate_list]
    }

    report_file = output_dir / "dedup_report.json"
    with open(report_file, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"完整报告已保存: {report_file}")


def main():
    # 配置路径
    base_dir = Path("/Users/Zhuanz/Documents/questionbank_system/question-deduplication-tool")
    data_dir = base_dir / "data" / "processed"
    results_dir = base_dir / "data" / "results"

    batch1_file = data_dir / "batch1_index.json"
    batch2_file = data_dir / "batch2_queries.json"

    # 检查文件
    if not batch1_file.exists():
        print(f"错误: 第一批数据文件不存在: {batch1_file}")
        print("请先运行 preprocess_batch1.py")
        sys.exit(1)

    if not batch2_file.exists():
        print(f"错误: 第二批数据文件不存在: {batch2_file}")
        print("请先运行 preprocess_batch2.py")
        sys.exit(1)

    print("=" * 60)
    print("试题查重工具")
    print("=" * 60)

    # 运行查重
    result = run_deduplication(
        str(batch1_file),
        str(batch2_file),
        str(results_dir),
        high_threshold=1500.0,  # 基于P99校准
        low_threshold=1000.0    # 基于P95校准
    )

    # 重新加载第二批数据用于保存
    with open(batch2_file, 'r', encoding='utf-8') as f:
        batch2_data = json.load(f)
    batch2_questions = batch2_data.get('questions', [])

    # 保存结果
    save_results(result, batch2_questions, str(results_dir))

    # 打印汇总
    print("\n" + "=" * 60)
    print("查重结果汇总")
    print("=" * 60)
    print(f"第二批总题数: {result.total_batch2}")
    print(f"  - 数学题（已查重）: {result.total_math}")
    print(f"  - 其他学科（直接保留）: {result.total_non_math}")
    print(f"\n数学题查重结果:")
    print(f"  - 高置信度重复（已移除）: {result.duplicates}")
    print(f"  - 可能重复（已移除，待复核）: {result.likely_duplicates}")
    print(f"  - 唯一题目（保留）: {result.unique}")
    print(f"\n最终可入库题目: {result.unique + result.total_non_math}")
    print("=" * 60)


if __name__ == "__main__":
    main()
