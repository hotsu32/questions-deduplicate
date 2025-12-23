"""
pytest配置文件

提供全局测试配置和共享的fixtures。
"""

import pytest
import tempfile
import shutil
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / 'src'
RANK_BM25_PATH = PROJECT_ROOT.parent / 'rank_bm25-0.2.2'
for candidate in (PROJECT_ROOT, SRC_PATH, RANK_BM25_PATH):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from src.models.question import (
    BaseProcessedQuestion,
    QuestionType,
    DifficultyLevel,
    GradeBand,
)



@pytest.fixture(scope="session")
def temp_dir():
    """创建临时目录"""
    temp_path = Path(tempfile.mkdtemp())
    yield temp_path
    shutil.rmtree(temp_path)


@pytest.fixture(scope="session")
def logs_dir(temp_dir):
    """创建日志目录"""
    logs_path = temp_dir / "logs"
    logs_path.mkdir(exist_ok=True)
    return logs_path


@pytest.fixture
def sample_json_data():
    """提供样本JSON数据"""
    return [
        {
            "id": "q001",
            "question_info": {
                "raw_content": {
                    "title": "<p>计算题目：$2 + 3 = ?$</p>",
                    "option_a": "4",
                    "option_b": "5",
                    "option_c": "6",
                    "option_d": "7"
                }
            },
            "answer_info": {
                "raw_content": {
                    "answer1": "B"
                }
            },
            "type": "选择题",
            "difficulty": "容易",
            "course": "数学",
            "grade": "小学三年级"
        },
        {
            "id": "q002",
            "question_info": {
                "raw_content": {
                    "title": "求解方程：\\[x^2 - 4 = 0\\]"
                }
            },
            "answer_info": {
                "raw_content": {
                    "answer1": "x = ±2"
                }
            },
            "solution_info": [
                {
                    "solution_info": "将方程变形为 $x^2 = 4$，所以 $x = ±\\sqrt{4} = ±2$"
                }
            ],
            "type": "解答题",
            "difficulty": "一般",
            "course": "数学",
            "grade": "初中八年级"
        }
    ]


@pytest.fixture
def sample_invalid_data():
    """提供无效样本数据"""
    return [
        {
            # 缺少ID
            "question_info": {
                "raw_content": {
                    "title": "太短"
                }
            },
            "answer_info": {
                "raw_content": {
                    "answer1": ""
                }
            },
            "type": "未知类型",
            "difficulty": "未知难度"
        },
        {
            "id": "invalid002",
            "question_info": {
                "raw_content": {
                    "title": ""  # 空标题
                }
            },
            "answer_info": {
                "raw_content": {
                    "answer1": "A" * 1000  # 过长答案
                }
            }
        }
    ]


# 配置pytest标记
def pytest_configure(config):
    """配置pytest标记"""
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')"
    )
    config.addinivalue_line(
        "markers", "integration: marks tests as integration tests"
    )
    config.addinivalue_line(
        "markers", "unit: marks tests as unit tests"
    )


# 测试收集钩子
def pytest_collection_modifyitems(config, items):
    """修改测试项，添加默认标记"""
    for item in items:
        # 根据文件路径添加标记
        if "integration" in str(item.fspath):
            item.add_marker(pytest.mark.integration)
        else:
            item.add_marker(pytest.mark.unit)



@pytest.fixture(scope="session")
def bm25_sample_questions():
    """构造在多个测试中复用的处理后题目集合。"""

    return [
        BaseProcessedQuestion(
            id="geometry_1",
            content="平行四边形中有一个角是直角，则该图形必然是矩形。",
            answer="正确",
            full_text="平行四边形中有一个角是直角，则该图形必然是矩形。 正确",
            type=QuestionType.TRUE_FALSE,
            difficulty=DifficultyLevel.EASY,
            grade="九年级",
            grade_band=GradeBand.MIDDLE,
            course="数学",
            knowledge_point="四边形性质",
            exam_point="矩形判定",
            chapter="四边形",
            edition="人教版",
        ),
        BaseProcessedQuestion(
            id="geometry_1_variant",
            content="有一个角是直角的平行四边形仍然是矩形，这道题考察矩形判定。",
            answer="与geometry_1结论一致",
            full_text="有一个角是直角的平行四边形仍然是矩形，这道题考察矩形判定。 与geometry_1结论一致",
            type=QuestionType.ESSAY,
            difficulty=DifficultyLevel.MEDIUM,
            grade="九年级",
            grade_band=GradeBand.MIDDLE,
            course="数学",
            knowledge_point="四边形性质",
            exam_point="矩形判定",
            chapter="四边形",
            edition="人教版",
        ),
        BaseProcessedQuestion(
            id="geometry_2",
            content="勾股定理：直角三角形斜边上的平方等于两直角边平方和。",
            answer="c^2 = a^2 + b^2",
            full_text="勾股定理：直角三角形斜边上的平方等于两直角边平方和。 c^2 = a^2 + b^2",
            type=QuestionType.ESSAY,
            difficulty=DifficultyLevel.MEDIUM,
            grade="八年级",
            grade_band=GradeBand.MIDDLE,
            course="数学",
            knowledge_point="勾股定理",
            exam_point="直角三角形",
            chapter="几何基础",
            edition="人教版",
        ),
        BaseProcessedQuestion(
            id="arithmetic_1",
            content="计算下列各式的值：2 + 3 × 4",
            answer="14",
            full_text="计算下列各式的值：2 + 3 × 4 14",
            type=QuestionType.CALCULATION,
            difficulty=DifficultyLevel.MEDIUM,
            grade="七年级",
            grade_band=GradeBand.MIDDLE,
            course="数学",
            knowledge_point="有理数运算",
            exam_point="混合运算",
            chapter="有理数",
            edition="人教版",
        ),
        BaseProcessedQuestion(
            id="algebra_1",
            content="一次函数 y=kx+b 的图像是一条斜率为k的直线。",
            answer="图像与y轴交于b",
            full_text="一次函数 y=kx+b 的图像是一条斜率为k的直线。 图像与y轴交于b",
            type=QuestionType.ESSAY,
            difficulty=DifficultyLevel.MEDIUM,
            grade="九年级",
            grade_band=GradeBand.MIDDLE,
            course="数学",
            knowledge_point="一次函数",
            exam_point="函数图像",
            chapter="函数",
            edition="人教版",
        ),
    ]
