#!/usr/bin/env python3
"""Evaluation-style tests that no longer depend on a huge dataset."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from src.engines.bm25_engine import BM25Engine


def build_evaluation_engine(bm25_sample_questions):
    engine = BM25Engine()
    engine.load_questions_from_list(bm25_sample_questions)
    return engine


def analyze_query(engine, query, expected_topics, top_k: int = 5):
    results = engine.search(query, top_k=top_k, threshold=0.0)

    coverage = {}
    for topic in expected_topics:
        topic_lower = topic.lower()
        coverage[topic] = any(
            topic_lower in (
                result.similar_question.content + " " + result.similar_question.answer
            ).lower()
            for result in results
        )

    return {
        "results": results,
        "coverage": coverage,
        "coverage_rate": sum(coverage.values()) / len(expected_topics) if expected_topics else 0.0,
    }


def test_evaluation_hits_expected_topics(bm25_sample_questions):
    engine = build_evaluation_engine(bm25_sample_questions)

    analysis = analyze_query(engine, "平行四边形 直角 矩形", ["平行四边形", "矩形"])

    assert analysis["results"], "engine should return at least one result"
    assert analysis["coverage_rate"] == pytest.approx(1.0)


def test_evaluation_partial_coverage(bm25_sample_questions):
    engine = build_evaluation_engine(bm25_sample_questions)

    topics = ["勾股定理", "圆周率"]
    analysis = analyze_query(engine, "勾股定理 应用", topics)

    # 只有一个主题能够匹配
    assert analysis["coverage"]["勾股定理"] is True
    assert analysis["coverage"]["圆周率"] is False
    assert 0 < analysis["coverage_rate"] < 1


def test_evaluation_handles_irrelevant_query(bm25_sample_questions):
    engine = build_evaluation_engine(bm25_sample_questions)

    analysis = analyze_query(engine, "DNA 遗传物质", ["化学实验"])

    assert analysis["results"], "BM25 仍会返回低分结果"
    assert analysis["coverage"]["化学实验"] is False
    assert analysis["coverage_rate"] == 0
