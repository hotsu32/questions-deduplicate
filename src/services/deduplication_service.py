"""
问题查重业务服务

提供高级的问题查重业务逻辑封装。
"""

import time
from typing import List, Optional
try:
    from ..engines.bm25_engine import BM25Engine
    from ..models.question import BaseProcessedQuestion
except ImportError:
    # 使用绝对导入
    from src.engines.bm25_engine import BM25Engine
    from src.models.question import BaseProcessedQuestion


class SearchResult:
    """搜索结果"""
    def __init__(self, question: BaseProcessedQuestion, similarity_score: float):
        self.similar_question = question
        self.similarity_score = similarity_score


class DeduplicationService:
    """问题查重服务"""
    
    def __init__(self, engine: BM25Engine):
        self.engine = engine
    
    def check_duplicate(
        self, 
        question: str, 
        threshold: float = 0.5, 
        top_k: int = 5, 
        exclude_id: Optional[str] = None
    ) -> List[SearchResult]:
        """
        检查问题重复
        
        Args:
            question: 问题文本
            threshold: 相似度阈值
            top_k: 返回结果数量
            exclude_id: 排除的问题ID
            
        Returns:
            搜索结果列表
        """
        return self.engine.search(
            query=question,
            top_k=top_k,
            threshold=threshold,
            exclude_id=exclude_id
        )
    
    def search_similar(
        self, 
        query: str, 
        threshold: float = 0.5, 
        top_k: int = 5
    ) -> List[SearchResult]:
        """
        搜索相似问题
        
        Args:
            query: 搜索查询
            threshold: 相似度阈值
            top_k: 返回结果数量
            
        Returns:
            搜索结果列表
        """
        return self.engine.search(query=query, top_k=top_k, threshold=threshold)
    
    def get_stats(self) -> dict:
        """获取引擎统计信息"""
        return self.engine.get_stats()
    
    def is_healthy(self) -> bool:
        """检查服务是否健康"""
        try:
            self.engine.get_stats()
            return True
        except Exception:
            return False