"""
BM25搜索引擎实现

基于rank-bm25库实现的问题相似度搜索引擎，支持快速检索相似题目。
"""

import json
import time
import logging
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
try:
    import jieba
except ImportError:  # pragma: no cover - fallback for restricted environments
    jieba = None
from rank_bm25 import BM25Okapi, BM25L, BM25Plus

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    from ..models.question import BaseProcessedQuestion, SimilarityResult, QuestionType, GradeBand
except ImportError:
    # 使用绝对导入
    from models.question import BaseProcessedQuestion, SimilarityResult, QuestionType, GradeBand


class FieldSearchConfig:
    """字段搜索配置"""

    def __init__(self, fields: List[str] = None, weights: Dict[str, float] = None):
        """
        初始化字段搜索配置

        Args:
            fields: 要搜索的字段列表，默认为 ['full_text']
            weights: 字段权重字典，例如 {'content': 0.6, 'answer': 0.4}
        """
        self.fields = fields or ['full_text']
        self.weights = weights or {field: 1.0 for field in self.fields}

        # 验证字段有效性
        valid_fields = ['content', 'answer', 'full_text']
        for field in self.fields:
            if field not in valid_fields:
                raise ValueError(f"不支持的字段: {field}. 支持的字段: {valid_fields}")

        # 确保所有字段都有权重
        for field in self.fields:
            if field not in self.weights:
                self.weights[field] = 1.0


class BM25Engine:
    """
    BM25搜索引擎

    支持多种BM25算法变体，提供高效的问题相似度检索功能。
    """

    # BM25算法类型
    ALGORITHM_TYPES = {
        "okapi": BM25Okapi,
        "bm25l": BM25L,
        "bm25plus": BM25Plus
    }

    def __init__(
        self,
        algorithm_type: str = "okapi",
        k1: float = 1.2,
        b: float = 0.75,
        epsilon: float = 0.25,
        cache_size: int = 1000,
        field_config: Optional[FieldSearchConfig] = None
    ):
        """
        初始化BM25搜索引擎

        Args:
            algorithm_type: BM25算法类型 ("okapi", "bm25l", "bm25plus")
            k1: BM25参数k1，控制词频饱和度
            b: BM25参数b，控制文档长度归一化
            epsilon: BM25L参数，下界平滑
            cache_size: 查询结果缓存大小
            field_config: 字段搜索配置
        """
        self.algorithm_type = algorithm_type.lower()
        self.k1 = k1
        self.b = b
        self.epsilon = epsilon
        self.cache_size = cache_size
        self.field_config = field_config or FieldSearchConfig()

        # 核心数据结构 - 支持多字段
        self.bm25_models: Dict[str, Any] = {}
        self.questions: List[BaseProcessedQuestion] = []
        self.tokenized_corpus: Dict[str, List[List[str]]] = {}
        self.question_id_to_index: Dict[str, int] = {}

        # 查询缓存
        self.query_cache: Dict[str, List[SimilarityResult]] = {}

        # 统计信息
        self.stats = {
            "total_questions": 0,
            "index_time": 0.0,
            "query_count": 0,
            "cache_hits": 0
        }

        logger.info(f"BM25引擎初始化完成 - 算法: {algorithm_type}, k1: {k1}, b: {b}, 搜索字段: {self.field_config.fields}")

    def _preprocess_text(self, text: str) -> List[str]:
        """
        文本预处理和分词

        Args:
            text: 原始文本

        Returns:
            分词后的词汇列表
        """
        if not text or not isinstance(text, str):
            return []

        # 转换为小写并去除空白
        text = text.strip().lower()

        if jieba is not None:
            tokens = list(jieba.cut(text))
        else:
            tokens = text.split()

        # 过滤空白和单字符（保留有意义的单字）
        tokens = [token.strip() for token in tokens if token.strip() and len(token.strip()) > 0]

        return tokens

    def _build_index(self) -> None:
        """构建BM25索引 - 支持多字段"""
        start_time = time.time()

        logger.info(f"开始构建BM25索引，问题数量: {len(self.questions)}, 搜索字段: {self.field_config.fields}")

        # 为每个字段构建索引
        self.tokenized_corpus = {}
        for field in self.field_config.fields:
            self.tokenized_corpus[field] = []

        # 预处理所有问题文本
        for question in self.questions:
            for field in self.field_config.fields:
                # 获取字段文本
                if field == 'content':
                    text = question.content
                elif field == 'answer':
                    text = question.answer
                else:  # full_text
                    text = question.full_text

                # 分词处理
                tokens = self._preprocess_text(text)
                self.tokenized_corpus[field].append(tokens)

        # 构建ID到索引的映射
        self.question_id_to_index = {
            question.id: idx for idx, question in enumerate(self.questions)
        }

        # 为每个字段创建BM25模型
        algorithm_class = self.ALGORITHM_TYPES.get(self.algorithm_type, BM25Okapi)

        for field in self.field_config.fields:
            corpus = self.tokenized_corpus[field]

            if self.algorithm_type == "bm25l":
                self.bm25_models[field] = algorithm_class(
                    corpus,
                    k1=self.k1,
                    b=self.b,
                    epsilon=self.epsilon
                )
            else:
                self.bm25_models[field] = algorithm_class(
                    corpus,
                    k1=self.k1,
                    b=self.b
                )

            logger.info(f"字段 '{field}' 索引构建完成，文档数: {len(corpus)}")

        # 更新统计信息
        self.stats["total_questions"] = len(self.questions)
        self.stats["index_time"] = time.time() - start_time

        logger.info(f"BM25索引构建完成，耗时: {self.stats['index_time']:.2f}秒")

    def load_questions_from_file(self, file_path: str) -> None:
        """
        从JSON文件加载问题数据

        Args:
            file_path: 问题数据文件路径
        """
        logger.info(f"从文件加载问题数据: {file_path}")

        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"问题数据文件不存在: {file_path}")

        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # 解析问题数据
        loaded_questions = []

        # 如果数据是字典，尝试找到问题列表
        if isinstance(data, dict):
            # 检查可能的键名
            for key in ['processed_questions', 'processed_data', 'questions', 'data', 'items']:
                if key in data and isinstance(data[key], list):
                    data = data[key]
                    break
            else:
                # 如果没有找到列表键，抛出错误并显示可用的键
                logger.error(f"数据文件格式错误，可用键: {list(data.keys())}")
                raise ValueError(f"期望问题列表，但数据是字典格式。可用键: {list(data.keys())}")

        # 确保数据是列表格式
        if not isinstance(data, list):
            raise ValueError(f"期望数据格式为列表，实际格式: {type(data)}")

        for item in data:
            try:
                # 跳过元数据和非字典项
                if not isinstance(item, dict) or 'id' not in item:
                    continue

                # 提取元数据信息
                metadata = item.get('metadata', {})

                question = BaseProcessedQuestion(
                    id=item['id'],
                    content=item.get('content', ''),
                    answer=item.get('answer', ''),
                    full_text=item.get('full_text', f"{item.get('content', '')} {item.get('answer', '')}"),
                    type=QuestionType(item.get('type', '未知类型')),
                    difficulty=item.get('difficulty', '未知难度'),
                    grade=item.get('grade', ''),
                    grade_band=GradeBand(metadata.get('grade_band', '未知学段')),
                    course=metadata.get('course', ''),
                    knowledge_point=metadata.get('knowledge_point', ''),
                    exam_point=metadata.get('exam_point', ''),
                    chapter=metadata.get('chapter', ''),
                    edition=metadata.get('edition', ''),
                    options=item.get('options', [])
                )
                loaded_questions.append(question)

            except Exception as e:
                logger.warning(f"解析问题数据失败，跳过ID {item.get('id', 'unknown')}: {e}")
                continue

        if not loaded_questions:
            raise ValueError("没有成功加载任何问题数据")

        self.questions = loaded_questions
        self._build_index()

        logger.info(f"成功加载 {len(self.questions)} 个问题")

    def load_questions_from_list(self, questions: List[BaseProcessedQuestion]) -> None:
        """
        从问题列表加载数据

        Args:
            questions: 问题对象列表
        """
        if not questions:
            raise ValueError("问题列表不能为空")

        self.questions = questions
        self._build_index()

        logger.info(f"从列表加载 {len(self.questions)} 个问题")

    def _get_cache_key(self, query: str, top_k: int, threshold: float, search_fields: List[str] = None) -> str:
        """生成缓存键 - 支持多字段"""
        fields_key = "_".join(sorted(search_fields or []))
        return f"{hash(query)}_{top_k}_{threshold}_{fields_key}"

    def search(
        self,
        query: str,
        top_k: int = 10,
        threshold: float = 0.0,
        exclude_id: Optional[str] = None,
        search_fields: Optional[List[str]] = None
    ) -> List[SimilarityResult]:
        """
        搜索相似问题 - 支持多字段和加权搜索

        Args:
            query: 查询文本
            top_k: 返回结果数量
            threshold: 相似度阈值
            exclude_id: 排除的问题ID
            search_fields: 指定搜索字段，如果为None则使用配置的字段

        Returns:
            相似度结果列表
        """
        if not self.bm25_models:
            raise RuntimeError("BM25模型未初始化，请先加载问题数据")

        # 确定搜索字段
        fields_to_search = search_fields or self.field_config.fields

        # 验证搜索字段
        for field in fields_to_search:
            if field not in self.bm25_models:
                raise ValueError(f"字段 '{field}' 未构建索引")

        # 检查缓存
        cache_key = self._get_cache_key(query, top_k, threshold, fields_to_search)
        if cache_key in self.query_cache:
            self.stats["cache_hits"] += 1
            logger.debug(f"缓存命中: {query[:50]}...")
            return self.query_cache[cache_key]

        start_time = time.time()
        self.stats["query_count"] += 1

        # 预处理查询
        query_tokens = self._preprocess_text(query)
        if not query_tokens:
            logger.warning(f"查询文本为空或无效: {query}")
            return []

        # 多字段搜索 - 合并分数
        combined_scores = {}
        for field in fields_to_search:
            # 获取该字段的BM25分数
            field_scores = self.bm25_models[field].get_scores(query_tokens)
            weight = self.field_config.weights.get(field, 1.0)

            # 加权合并分数
            for idx, score in enumerate(field_scores):
                if idx not in combined_scores:
                    combined_scores[idx] = 0.0
                combined_scores[idx] += score * weight

        # 获取分数最高的文档索引
        sorted_indices = sorted(combined_scores.keys(),
                              key=lambda idx: combined_scores[idx],
                              reverse=True)

        # 构建结果
        results = []
        for idx in sorted_indices:
            if len(results) >= top_k:
                break

            score = combined_scores[idx]
            if score < threshold:
                continue

            question = self.questions[idx]

            # 排除指定ID的问题
            if exclude_id and question.id == exclude_id:
                continue

            # 创建相似度结果 - 使用原始BM25分数
            similarity_result = SimilarityResult(
                question_id="",  # 查询问题ID，这里暂时为空
                similar_question_id=question.id,
                similarity_score=score,  # 使用原始BM25分数
                text_similarity=score,
                similar_question=question
            )

            results.append(similarity_result)

        # 缓存结果
        if len(self.query_cache) >= self.cache_size:
            # 清除最旧的缓存项
            oldest_key = next(iter(self.query_cache))
            del self.query_cache[oldest_key]

        self.query_cache[cache_key] = results

        query_time = time.time() - start_time
        logger.debug(f"查询完成: {query[:50]}..., 耗时: {query_time:.3f}秒, 结果数: {len(results)}")

        return results

    def find_duplicates(
        self,
        question: BaseProcessedQuestion,
        threshold: float = 0.8,
        search_fields: Optional[List[str]] = None
    ) -> List[SimilarityResult]:
        """
        查找重复问题

        Args:
            question: 待检查的问题
            threshold: 重复判定阈值
            search_fields: 指定搜索字段，如果为None则使用配置的字段

        Returns:
            重复问题列表
        """
        similar_questions = self.search(
            query=question.full_text,
            top_k=20,
            threshold=threshold * 8.0,  # BM25分数阈值
            exclude_id=question.id,
            search_fields=search_fields
        )

        # 过滤高相似度问题
        duplicates = [
            result for result in similar_questions
            if result.similarity_score >= threshold
        ]

        logger.info(f"为问题 {question.id[:8]}... 找到 {len(duplicates)} 个重复问题")

        return duplicates

    def get_stats(self) -> Dict[str, Any]:
        """获取引擎统计信息"""
        cache_hit_rate = 0.0
        if self.stats["query_count"] > 0:
            cache_hit_rate = self.stats["cache_hits"] / self.stats["query_count"]

        return {
            **self.stats,
            "cache_hit_rate": cache_hit_rate,
            "cache_size": len(self.query_cache),
            "algorithm_type": self.algorithm_type,
            "parameters": {
                "k1": self.k1,
                "b": self.b,
                "epsilon": self.epsilon if self.algorithm_type == "bm25l" else None
            }
        }

    def clear_cache(self) -> None:
        """清除查询缓存"""
        self.query_cache.clear()
        logger.info("查询缓存已清除")

    def save_index(self, file_path: str) -> None:
        """
        保存索引到文件（暂时保存基本统计信息）

        Args:
            file_path: 保存路径
        """
        index_data = {
            "stats": self.stats,
            "algorithm_type": self.algorithm_type,
            "parameters": {
                "k1": self.k1,
                "b": self.b,
                "epsilon": self.epsilon
            },
            "question_count": len(self.questions),
            "save_time": time.time()
        }

        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(index_data, f, ensure_ascii=False, indent=2)

        logger.info(f"索引信息已保存到: {file_path}")


def create_bm25_engine(
    data_file: str,
    algorithm_type: str = "okapi",
    k1: float = 1.2,
    b: float = 0.75,
    field_config: Optional[FieldSearchConfig] = None
) -> BM25Engine:
    """
    便捷函数：创建并初始化BM25引擎

    Args:
        data_file: 问题数据文件路径
        algorithm_type: BM25算法类型
        k1: BM25参数k1
        b: BM25参数b
        field_config: 字段搜索配置

    Returns:
        初始化完成的BM25引擎
    """
    engine = BM25Engine(
        algorithm_type=algorithm_type,
        k1=k1,
        b=b,
        field_config=field_config
    )
    engine.load_questions_from_file(data_file)
    return engine


def create_content_only_engine(data_file: str) -> BM25Engine:
    """
    创建仅搜索题干的引擎

    Args:
        data_file: 问题数据文件路径

    Returns:
        仅搜索题干的BM25引擎
    """
    field_config = FieldSearchConfig(fields=['content'])
    return create_bm25_engine(data_file, field_config=field_config)


def create_content_answer_engine(data_file: str, content_weight: float = 0.6, answer_weight: float = 0.4) -> BM25Engine:
    """
    创建搜索题干+答案的引擎

    Args:
        data_file: 问题数据文件路径
        content_weight: 题干权重
        answer_weight: 答案权重

    Returns:
        搜索题干+答案的BM25引擎
    """
    field_config = FieldSearchConfig(
        fields=['content', 'answer'],
        weights={'content': content_weight, 'answer': answer_weight}
    )
    return create_bm25_engine(data_file, field_config=field_config)


def create_full_text_engine(data_file: str) -> BM25Engine:
    """
    创建搜索全文的引擎（默认配置）

    Args:
        data_file: 问题数据文件路径

    Returns:
        搜索全文的BM25引擎
    """
    return create_bm25_engine(data_file)
