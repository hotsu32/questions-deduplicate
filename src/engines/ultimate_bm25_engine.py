#!/usr/bin/env python3
"""
BM25终极测试引擎
专门为终极性能测试设计的BM25引擎，支持灵活的数据加载和配置
"""

import json
import time
import logging
from typing import List, Dict, Any, Optional, Tuple, NamedTuple
from pathlib import Path
try:
    import jieba
except ImportError:  # pragma: no cover - fallback for restricted environments
    jieba = None
from rank_bm25 import BM25Okapi, BM25L, BM25Plus
from collections import defaultdict
from config.parameter_validator import BM25ParameterValidator, check_parameter_health

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 数据结构定义
class TestQuery(NamedTuple):
    """测试查询"""
    id: str
    text: str
    source_question_id: str
    field_config_name: str
    metadata: Dict[str, Any]

class TestResult(NamedTuple):
    """测试结果"""
    config_id: str
    field_config_name: str
    algorithm_name: str
    parameters: Dict[str, float]
    hit_at_1: float
    hit_at_3: float
    hit_at_5: float
    hit_at_10: float
    mrr: float
    avg_response_time: float
    construction_time: float

class FieldConfiguration(NamedTuple):
    """字段配置"""
    name: str
    fields: List[str]
    weights: Dict[str, float]

class AlgorithmConfiguration(NamedTuple):
    """算法配置"""
    name: str
    parameters: List[str]
    parameter_space: Dict[str, List[float]]

class TestConfiguration(NamedTuple):
    """测试配置"""
    id: str
    field_config: FieldConfiguration
    algorithm_config: AlgorithmConfiguration
    parameter_combination: Dict[str, float]

class UltimateBM25Engine:
    """BM25终极测试引擎"""

    # BM25算法类型映射
    ALGORITHM_TYPES = {
        "okapi": BM25Okapi,
        "bm25l": BM25L,
        "bm25plus": BM25Plus
    }

    def __init__(self, field_config: FieldConfiguration,
                 algorithm_config: AlgorithmConfiguration,
                 parameter_combination: Dict[str, float]):
        """
        初始化终极测试引擎

        Args:
            field_config: 字段配置
            algorithm_config: 算法配置
            parameter_combination: 参数组合
        """
        self.field_config = field_config
        self.algorithm_config = algorithm_config
        self.parameter_combination = parameter_combination

        # 参数验证 - 关键步骤
        self._validate_and_apply_parameters()

        # 核心数据结构
        self.bm25_models: Dict[str, Any] = {}
        self.questions: List[Dict] = []
        self.tokenized_corpus: Dict[str, List[List[str]]] = {}
        self.question_id_to_index: Dict[str, int] = {}

        # 性能统计
        self.stats = {
            "total_questions": 0,
            "index_time": 0.0,
            "query_count": 0,
            "total_query_time": 0.0
        }

    def _validate_and_apply_parameters(self):
        """验证并应用参数"""
        try:
            # 创建参数验证器
            validator = BM25ParameterValidator()

            # 执行全面的参数健康检查
            health_report = check_parameter_health(
                self.algorithm_config.name,
                self.parameter_combination
            )

            # 记录参数健康状态
            logger.info(f"🔍 {self.algorithm_config.name.upper()} 算法参数健康检查:")
            logger.info(f"   参数: {self.parameter_combination}")
            logger.info(f"   有效性: {'✅ 通过' if health_report['is_valid'] else '❌ 失败'}")

            # 如果有关键问题，立即报错并阻止继续
            if health_report['critical_issues']:
                logger.error("🚨 发现关键参数问题!")
                for issue in health_report['critical_issues']:
                    logger.error(f"   ❌ {issue}")
                raise ValueError(f"关键参数验证失败: {health_report['critical_issues'][0]}")

            # 如果有普通错误，记录警告但允许继续
            if health_report['errors']:
                logger.warning("⚠️ 参数验证发现错误:")
                for error in health_report['errors']:
                    logger.warning(f"   ⚠️ {error}")

            # 记录警告信息
            if health_report['warnings']:
                logger.info("💡 参数建议:")
                for warning in health_report['warnings']:
                    logger.info(f"   💡 {warning}")

            # 应用安全默认参数（如果某些参数缺失）
            safe_defaults = validator.get_parameter_defaults(self.algorithm_config.name)
            validated_params = safe_defaults.copy()
            validated_params.update(self.parameter_combination)

            # 提取验证后的参数
            self.k1 = validated_params.get('k1', 1.5)  # 使用官方默认值
            self.b = validated_params.get('b', 0.75)
            self.delta = validated_params.get('delta', 0.25)

            # 根据算法类型设置正确的默认值
            if self.algorithm_config.name == 'bm25l':
                self.delta = validated_params.get('delta', 0.5)  # BM25L官方默认
            elif self.algorithm_config.name == 'bm25plus':
                self.delta = validated_params.get('delta', 1.0)  # BM25Plus官方默认

            logger.info(f"✅ 参数验证完成，最终参数: k1={self.k1}, b={self.b}, delta={self.delta}")

        except Exception as e:
            logger.error(f"❌ 参数验证失败: {e}")
            raise ValueError(f"参数验证失败: {e}")

    def _preprocess_text(self, text: str) -> List[str]:
        """文本预处理和分词"""
        if not text or not isinstance(text, str):
            return []

        # 转换为小写并去除空白
        text = str(text).strip().lower()

        if jieba is not None:
            tokens = list(jieba.cut(text))
        else:
            tokens = text.split()

        # 过滤空白和单字符
        tokens = [token.strip() for token in tokens if token.strip() and len(token.strip()) > 0]

        return tokens

    def _build_index(self, questions: List[Dict]) -> None:
        """构建BM25索引"""
        start_time = time.time()
        self.questions = questions

        logger.info(f"开始构建BM25索引")
        logger.info(f"   算法: {self.algorithm_config.name}")
        logger.info(f"   参数: {self.parameter_combination}")
        logger.info(f"   字段: {self.field_config.fields}")
        logger.info(f"   题目数: {len(questions)}")

        # 为每个字段准备语料库
        self.tokenized_corpus = {}
        for field in self.field_config.fields:
            self.tokenized_corpus[field] = []

        # 预处理所有问题文本
        for question in questions:
            for field in self.field_config.fields:
                # 获取字段文本
                text = self._get_field_text(question, field)
                tokens = self._preprocess_text(text)
                self.tokenized_corpus[field].append(tokens)

        # 构建ID到索引的映射
        self.question_id_to_index = {
            question['id']: idx for idx, question in enumerate(questions)
        }

        # 为每个字段创建BM25模型
        algorithm_class = self.ALGORITHM_TYPES.get(self.algorithm_config.name, BM25Okapi)

        for field in self.field_config.fields:
            corpus = self.tokenized_corpus[field]

            try:
                if self.algorithm_config.name == "bm25l":
                    self.bm25_models[field] = algorithm_class(
                        corpus,
                        k1=self.k1,
                        b=self.b,
                        delta=self.delta  # BM25L uses delta parameter
                    )
                elif self.algorithm_config.name == "bm25plus":
                    self.bm25_models[field] = algorithm_class(
                        corpus,
                        k1=self.k1,
                        b=self.b,
                        delta=self.delta
                    )
                else:  # okapi
                    self.bm25_models[field] = algorithm_class(
                        corpus,
                        k1=self.k1,
                        b=self.b
                    )

                logger.info(f"   字段 '{field}' 索引构建完成")

            except Exception as e:
                logger.error(f"构建字段 '{field}' 索引失败: {e}")
                raise

        # 更新统计信息
        self.stats["total_questions"] = len(questions)
        self.stats["index_time"] = time.time() - start_time

        logger.info(f"BM25索引构建完成，耗时: {self.stats['index_time']:.2f}秒")

    def _get_field_text(self, question: Dict, field: str) -> str:
        """获取题目字段文本"""
        try:
            if not question or not isinstance(question, dict):
                return ''

            if field == 'content':
                content = question.get('content')
                return str(content) if content is not None else ''
            elif field == 'answer':
                answer = question.get('answer')
                return str(answer) if answer is not None else ''
            elif field == 'full_text':
                # 优先使用full_text字段，如果没有则拼接
                full_text = question.get('full_text')
                if full_text is not None:
                    return str(full_text)
                else:
                    content = question.get('content', '')
                    answer = question.get('answer', '')
                    # 安全拼接，处理None值
                    content_str = str(content) if content is not None else ''
                    answer_str = str(answer) if answer is not None else ''
                    return f"{content_str} {answer_str}".strip()
            else:
                return ''
        except Exception as e:
            logger.warning(f"Error getting field text for field '{field}': {e}")
            return ''

    def build_query_text(self, question: Dict) -> str:
        """根据字段配置构建查询文本"""
        query_parts = []

        for field in self.field_config.fields:
            text = self._get_field_text(question, field)
            if text.strip():
                query_parts.append(text.strip())

        return ' '.join(query_parts)

    @staticmethod
    def build_query_text_static(question: Dict, field_config) -> str:
        """静态方法：根据字段配置构建查询文本"""
        query_parts = []

        for field in field_config.fields:
            text = UltimateBM25Engine._get_field_text_static(question, field)
            if text and text.strip():
                query_parts.append(text.strip())

        return ' '.join(query_parts)

    @staticmethod
    def _get_field_text_static(question: Dict, field: str) -> str:
        """静态方法：获取题目字段文本"""
        try:
            if not question or not isinstance(question, dict):
                return ''

            if field == 'content':
                content = question.get('content')
                return str(content) if content is not None else ''
            elif field == 'answer':
                answer = question.get('answer')
                return str(answer) if answer is not None else ''
            elif field == 'full_text':
                # 优先使用full_text字段，如果没有则拼接
                full_text = question.get('full_text')
                if full_text is not None:
                    return str(full_text)
                else:
                    content = question.get('content', '')
                    answer = question.get('answer', '')
                    # 安全拼接，处理None值
                    content_str = str(content) if content is not None else ''
                    answer_str = str(answer) if answer is not None else ''
                    return f"{content_str} {answer_str}".strip()
            else:
                return ''
        except Exception as e:
            # 记录错误但返回空字符串，避免测试中断
            import logging
            logger = logging.getLogger(__name__)
            logger.warning(f"Error getting field text for field '{field}': {e}")
            return ''

    def search(self, query: str, top_k: int = 10) -> List[Dict]:
        """
        搜索相似题目

        Args:
            query: 查询文本
            top_k: 返回结果数量

        Returns:
            搜索结果列表，每个结果包含 {'id': str, 'score': float}
        """
        if not self.bm25_models:
            raise RuntimeError("BM25模型未初始化")

        start_time = time.time()
        self.stats["query_count"] += 1

        # 预处理查询
        query_tokens = self._preprocess_text(query)
        if not query_tokens:
            return []

        # 多字段搜索 - 合并分数
        combined_scores = {}
        for field in self.field_config.fields:
            if field not in self.bm25_models:
                continue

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
        for idx in sorted_indices[:top_k]:
            question = self.questions[idx]
            results.append({
                'id': question['id'],
                'score': combined_scores[idx],
                'question': question
            })

        # 更新统计
        query_time = time.time() - start_time
        self.stats["total_query_time"] += query_time

        return results

    def test_queries(self, queries: List[TestQuery]) -> Dict[str, float]:
        """
        测试查询集合

        Args:
            queries: 测试查询列表

        Returns:
            测试指标字典
        """
        hit_counts = {1: 0, 3: 0, 5: 0, 10: 0}
        mrr_scores = []
        response_times = []

        for query in queries:
            start_time = time.time()
            results = self.search(query.text, top_k=10)
            response_time = time.time() - start_time
            response_times.append(response_time)

            # Hit@K计算
            result_ids = [r['id'] for r in results]
            expected_id = query.source_question_id

            for k in [1, 3, 5, 10]:
                if expected_id in result_ids[:k]:
                    hit_counts[k] += 1

            # MRR计算
            try:
                rank = result_ids.index(expected_id) + 1
                mrr_scores.append(1.0 / rank)
            except ValueError:
                mrr_scores.append(0.0)

        # 计算最终指标
        total_queries = len(queries)
        hit_at_k_rates = {k: hit_counts[k] / total_queries * 100 for k in hit_counts}
        avg_mrr = sum(mrr_scores) / len(mrr_scores) if mrr_scores else 0.0
        avg_response_time = sum(response_times) / len(response_times) if response_times else 0.0

        return {
            'hit_at_1': hit_at_k_rates[1],
            'hit_at_3': hit_at_k_rates[3],
            'hit_at_5': hit_at_k_rates[5],
            'hit_at_10': hit_at_k_rates[10],
            'mrr': avg_mrr,
            'avg_response_time': avg_response_time * 1000,  # 转换为毫秒
            'construction_time': self.stats['index_time']
        }

    def get_stats(self) -> Dict[str, Any]:
        """获取引擎统计信息"""
        return {
            **self.stats,
            "algorithm_type": self.algorithm_config.name,
            "parameters": self.parameter_combination,
            "field_config": self.field_config.name,
            "avg_query_time": (self.stats["total_query_time"] / self.stats["query_count"]
                              if self.stats["query_count"] > 0 else 0.0) * 1000
        }


def create_ultimate_engine(index_questions: List[Dict],
                          field_config: FieldConfiguration,
                          algorithm_config: AlgorithmConfiguration,
                          parameter_combination: Dict[str, float]) -> UltimateBM25Engine:
    """
    创建并初始化终极测试引擎

    Args:
        index_questions: 索引题目列表
        field_config: 字段配置
        algorithm_config: 算法配置
        parameter_combination: 参数组合

    Returns:
        初始化完成的终极测试引擎
    """
    engine = UltimateBM25Engine(field_config, algorithm_config, parameter_combination)
    engine._build_index(index_questions)
    return engine


def load_questions_from_json(json_file: str) -> List[Dict]:
    """
    从JSON文件加载题目数据

    Args:
        json_file: JSON文件路径

    Returns:
        题目列表
    """
    print(f"📂 加载数据: {json_file}")

    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 提取题目列表
    if isinstance(data, dict) and 'processed_questions' in data:
        questions = data['processed_questions']
    elif isinstance(data, dict) and 'questions' in data:
        questions = data['questions']
    elif isinstance(data, list):
        questions = data
    else:
        raise ValueError("数据格式错误，期望包含'processed_questions'或'questions'键的字典或题目列表")

    print(f"✅ 加载完成，共 {len(questions)} 个题目")
    return questions
