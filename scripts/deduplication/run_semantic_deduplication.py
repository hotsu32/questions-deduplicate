#!/usr/bin/env python3
"""
试题语义查重主脚本

使用Sentence-BERT对第二批待入库题目进行语义查重，与第一批已入库题目比对。
只有数学题才需要查重，其他学科直接保留。
"""

import json
import sys
import csv
import os
import time
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
from dataclasses import dataclass, field, asdict
from datetime import datetime
import numpy as np
import hashlib


def format_time(seconds: float) -> str:
    """格式化时间显示"""
    if seconds < 60:
        return f"{seconds:.0f}秒"
    elif seconds < 3600:
        minutes = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{minutes}分{secs}秒"
    else:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        return f"{hours}时{minutes}分"

try:
    from sentence_transformers import SentenceTransformer
    import faiss
except ImportError as e:
    print(f"缺少依赖: {e}")
    print("请安装: pip install sentence-transformers faiss-cpu")
    sys.exit(1)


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


class SemanticDeduplicator:
    """语义查重器"""

    def __init__(
        self,
        model_name: str = 'BAAI/bge-m3',
        high_threshold: float = 0.92,
        low_threshold: float = 0.85,
        cache_dir: Optional[Path] = None
    ):
        self.model_name = model_name
        self.high_threshold = high_threshold
        self.low_threshold = low_threshold
        self.cache_dir = cache_dir
        self.model = None
        self.index = None
        self.index_questions = []
        self.batch_size = 32  # 编码批次大小

    def load_model(self) -> None:
        """加载模型"""
        print(f"加载模型: {self.model_name}", flush=True)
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

        # 通过use_auth_token和local_files_only参数控制模型加载
        self.model = SentenceTransformer(self.model_name, trust_remote_code=True)
        elapsed = time.time() - start_time
        print(f"模型加载完成，耗时: {elapsed:.2f}秒", flush=True)

    def _get_cache_hash(self, questions: List[Dict[str, Any]]) -> str:
        """计算题目列表的哈希值用于缓存验证"""
        ids = [q.get('id', '') for q in questions]
        return hashlib.md5(json.dumps(ids, sort_keys=True).encode()).hexdigest()

    def _try_load_cache(self, questions: List[Dict[str, Any]]) -> Optional[np.ndarray]:
        """尝试从缓存加载向量"""
        if self.cache_dir is None:
            return None

        cache_file = self.cache_dir / "batch1_embeddings.npy"
        hash_file = self.cache_dir / "batch1_hash.txt"

        if not cache_file.exists() or not hash_file.exists():
            return None

        # 验证缓存有效性
        current_hash = self._get_cache_hash(questions)
        with open(hash_file, 'r') as f:
            cached_hash = f.read().strip()

        if current_hash != cached_hash:
            print("缓存失效（数据已变更），重新生成向量...", flush=True)
            return None

        print("从缓存加载向量嵌入...", flush=True)
        try:
            embeddings = np.load(cache_file)
            print(f"缓存加载成功，向量维度: {embeddings.shape}", flush=True)
            return embeddings
        except Exception as e:
            print(f"缓存加载失败: {e}，重新生成向量...", flush=True)
            return None

    def _save_cache(self, embeddings: np.ndarray, questions: List[Dict[str, Any]]) -> None:
        """保存向量到缓存"""
        if self.cache_dir is None:
            return

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = self.cache_dir / "batch1_embeddings.npy"
        hash_file = self.cache_dir / "batch1_hash.txt"

        np.save(cache_file, embeddings)
        with open(hash_file, 'w') as f:
            f.write(self._get_cache_hash(questions))

        print(f"向量已缓存到: {cache_file}", flush=True)

    def _encode_texts_with_progress(self, texts: List[str], desc: str = "编码") -> np.ndarray:
        """分批编码文本并显示详细进度"""
        total = len(texts)
        total_batches = (total - 1) // self.batch_size + 1
        embeddings_list = []
        start_time = time.time()

        for i in range(0, total, self.batch_size):
            batch_texts = texts[i:i + self.batch_size]
            batch_num = i // self.batch_size + 1

            batch_embeddings = self.model.encode(
                batch_texts,
                convert_to_numpy=True,
                normalize_embeddings=True,
                batch_size=len(batch_texts)
            )
            embeddings_list.append(batch_embeddings)

            # 计算进度和ETA
            processed = min(i + self.batch_size, total)
            elapsed = time.time() - start_time
            speed = processed / elapsed if elapsed > 0 else 0
            remaining = (total - processed) / speed if speed > 0 else 0

            print(f"\r[{desc}] 批次 {batch_num}/{total_batches} | "
                  f"进度 {100*processed/total:.1f}% | "
                  f"已处理 {processed}/{total} | "
                  f"速度 {speed:.1f}题/秒 | "
                  f"剩余 ~{format_time(remaining)}", end='', flush=True)

        print()  # 换行
        return np.vstack(embeddings_list)

    def build_index(self, questions: List[Dict[str, Any]]) -> None:
        """构建FAISS向量索引（支持缓存）"""
        if self.model is None:
            self.load_model()

        print(f"\n构建向量索引，题目数量: {len(questions)}", flush=True)
        start_time = time.time()

        self.index_questions = questions

        # 尝试从缓存加载
        embeddings = self._try_load_cache(questions)

        if embeddings is None:
            # 提取文本
            texts = []
            for q in questions:
                full_text = f"{q.get('content', '')} {q.get('answer', '')} {q.get('explanation', '')}"
                texts.append(full_text)

            # 分批生成向量
            embeddings = self._encode_texts_with_progress(texts, desc="索引构建")

            # 保存缓存
            self._save_cache(embeddings, questions)

        # 构建FAISS索引
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings.astype(np.float32))

        elapsed = time.time() - start_time
        print(f"索引构建完成，耗时: {format_time(elapsed)}，向量维度: {dimension}", flush=True)

    def search(self, query_text: str, top_k: int = 5) -> List[Tuple[int, float]]:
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

    def batch_search(self, query_embeddings: np.ndarray, top_k: int = 3) -> Tuple[np.ndarray, np.ndarray]:
        """批量搜索相似题目"""
        if self.index is None:
            raise RuntimeError("索引未构建")

        scores, indices = self.index.search(query_embeddings.astype(np.float32), top_k)
        return scores, indices

    def encode_questions(self, questions: List[Dict[str, Any]]) -> np.ndarray:
        """编码题目列表为向量"""
        texts = []
        for q in questions:
            full_text = f"{q.get('content', '')} {q.get('answer', '')} {q.get('explanation', '')}"
            texts.append(full_text)

        return self._encode_texts_with_progress(texts, desc="查询编码")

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

        # 判定
        if top_score >= self.high_threshold:
            decision = 'DUPLICATE'
        elif top_score >= self.low_threshold:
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
    print(f"加载第一批数据: {file_path}", flush=True)
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    questions = data.get('questions', [])
    print(f"加载完成，共 {len(questions)} 道题目")
    return questions


def load_batch2(file_path: str) -> List[Dict[str, Any]]:
    """加载第二批数据"""
    print(f"加载第二批数据: {file_path}", flush=True)
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    questions = data.get('questions', [])
    print(f"加载完成，共 {len(questions)} 道题目")
    return questions


def run_deduplication(
    batch1_file: str,
    batch2_file: str,
    output_dir: str,
    model_name: str = 'BAAI/bge-m3',
    high_threshold: float = 0.92,
    low_threshold: float = 0.85
) -> DeduplicationResult:
    """
    运行语义查重流程

    Args:
        batch1_file: 第一批数据文件路径
        batch2_file: 第二批数据文件路径
        output_dir: 输出目录
        model_name: Sentence-BERT模型名称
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

    # 缓存目录
    cache_dir = Path(output_dir).parent / "cache"

    # 创建查重器
    deduplicator = SemanticDeduplicator(
        model_name=model_name,
        high_threshold=high_threshold,
        low_threshold=low_threshold,
        cache_dir=cache_dir
    )

    # 构建索引
    deduplicator.build_index(batch1_questions)

    # 批量编码查询题目
    print(f"\n开始查重（批量模式）...", flush=True)
    print(f"编码 {len(math_questions)} 道数学题目...", flush=True)
    query_embeddings = deduplicator.encode_questions(math_questions)

    # 批量搜索
    print(f"\n批量搜索相似题目...", flush=True)
    search_start = time.time()
    scores, indices = deduplicator.batch_search(query_embeddings, top_k=3)
    search_elapsed = time.time() - search_start
    print(f"批量搜索完成，耗时: {format_time(search_elapsed)}", flush=True)

    # 判定结果
    print(f"\n分析匹配结果...", flush=True)
    for i, (score_row, idx_row) in enumerate(zip(scores, indices)):
        question = math_questions[i]
        top_score = float(score_row[0])
        top_idx = int(idx_row[0])

        # 判定
        if top_score >= high_threshold:
            decision = 'DUPLICATE'
            result.duplicates += 1
            match_q = batch1_questions[top_idx]
            match_info = DuplicateMatch(
                query_id=question.get('id', ''),
                query_content=question.get('content', '')[:200],
                match_id=match_q.get('id', ''),
                match_content=match_q.get('content', '')[:200],
                score=top_score,
                decision=decision
            )
            result.duplicate_list.append(match_info)
        elif top_score >= low_threshold:
            decision = 'LIKELY_DUPLICATE'
            result.likely_duplicates += 1
            match_q = batch1_questions[top_idx]
            match_info = DuplicateMatch(
                query_id=question.get('id', ''),
                query_content=question.get('content', '')[:200],
                match_id=match_q.get('id', ''),
                match_content=match_q.get('content', '')[:200],
                score=top_score,
                decision=decision
            )
            result.likely_duplicate_list.append(match_info)
        else:
            result.unique += 1
            result.unique_ids.append(question.get('id', ''))

        # 每500道题显示进度
        if (i + 1) % 500 == 0 or i == len(math_questions) - 1:
            print(f"\r[结果分析] {i + 1}/{len(math_questions)} | "
                  f"重复: {result.duplicates} | 可疑: {result.likely_duplicates} | 唯一: {result.unique}",
                  end='', flush=True)

    print()  # 换行

    return result


def save_results(
    result: DeduplicationResult,
    batch2_questions: List[Dict[str, Any]],
    output_dir: str,
    high_threshold: float,
    low_threshold: float
):
    """保存查重结果"""
    output_dir = Path(output_dir)

    # 1. 保存重复题目清单 (CSV)
    duplicate_file = output_dir / "duplicate_list.csv"
    with open(duplicate_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['query_id', 'query_content', 'match_id', 'match_content', 'score', 'decision'])
        for m in result.duplicate_list:
            writer.writerow([m.query_id, m.query_content, m.match_id, m.match_content, f"{m.score:.4f}", m.decision])
        for m in result.likely_duplicate_list:
            writer.writerow([m.query_id, m.query_content, m.match_id, m.match_content, f"{m.score:.4f}", m.decision])

    print(f"重复清单已保存: {duplicate_file}")

    # 2. 保存可疑题目清单 (CSV) - 仅包含 LIKELY_DUPLICATE
    suspicious_file = output_dir / "suspicious_list.csv"
    with open(suspicious_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['query_id', 'query_content', 'match_id', 'match_content', 'score', 'decision'])
        for m in result.likely_duplicate_list:
            writer.writerow([m.query_id, m.query_content, m.match_id, m.match_content, f"{m.score:.4f}", m.decision])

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
                "source": "第二批入库（语义查重后）",
                "processed_at": datetime.now().isoformat(),
                "original_count": result.total_batch2,
                "after_dedup_count": len(unique_questions),
                "removed_count": result.duplicates + result.likely_duplicates,
                "method": "Sentence-BERT语义相似度",
                "model": "BAAI/bge-m3"
            },
            "questions": unique_questions
        }, f, ensure_ascii=False, indent=2)

    print(f"去重后题目已保存: {unique_file} ({len(unique_questions)} 道)")

    # 5. 保存完整报告 (JSON)
    report = {
        "metadata": {
            "run_timestamp": datetime.now().isoformat(),
            "method": "Sentence-BERT语义相似度",
            "model": "BAAI/bge-m3",
            "high_threshold": high_threshold,
            "low_threshold": low_threshold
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
    # 配置路径（使用相对路径，基于脚本位置）
    script_dir = Path(__file__).resolve().parent
    base_dir = script_dir.parent.parent  # question-deduplication-tool/
    data_dir = base_dir / "data" / "processed"
    results_dir = base_dir / "data" / "results"

    batch1_file = data_dir / "batch1_index.json"
    batch2_file = data_dir / "batch2_queries.json"

    # 阈值配置
    HIGH_THRESHOLD = 0.92  # 高置信度重复
    LOW_THRESHOLD = 0.85   # 可能重复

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
    print("试题语义查重工具 (Sentence-BERT)")
    print("=" * 60)
    print(f"模型: BAAI/bge-m3")
    print(f"高阈值 (DUPLICATE): >= {HIGH_THRESHOLD}")
    print(f"低阈值 (LIKELY_DUPLICATE): >= {LOW_THRESHOLD}")

    # 运行查重
    result = run_deduplication(
        str(batch1_file),
        str(batch2_file),
        str(results_dir),
        model_name='BAAI/bge-m3',
        high_threshold=HIGH_THRESHOLD,
        low_threshold=LOW_THRESHOLD
    )

    # 重新加载第二批数据用于保存
    with open(batch2_file, 'r', encoding='utf-8') as f:
        batch2_data = json.load(f)
    batch2_questions = batch2_data.get('questions', [])

    # 保存结果
    save_results(result, batch2_questions, str(results_dir), HIGH_THRESHOLD, LOW_THRESHOLD)

    # 打印汇总
    print("\n" + "=" * 60)
    print("查重结果汇总")
    print("=" * 60)
    print(f"第二批总题数: {result.total_batch2}")
    print(f"  - 数学题（已查重）: {result.total_math}")
    print(f"  - 其他学科（直接保留）: {result.total_non_math}")
    print(f"\n数学题查重结果:")
    print(f"  - 高置信度重复（已移除，score >= {HIGH_THRESHOLD}）: {result.duplicates}")
    print(f"  - 可能重复（已移除，需复核，score >= {LOW_THRESHOLD}）: {result.likely_duplicates}")
    print(f"  - 唯一题目（保留）: {result.unique}")
    print(f"\n最终可入库题目: {result.unique + result.total_non_math}")
    print("=" * 60)


if __name__ == "__main__":
    main()
