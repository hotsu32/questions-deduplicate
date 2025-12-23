#!/usr/bin/env python3
"""
第一批入库数据预处理器

将 Elasticsearch 导出格式的 JSONL 文件转换为 BM25 查重可用的格式。
第一批数据全部为数学题目。
"""

import json
import re
import sys
import os
from pathlib import Path
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field, asdict
from datetime import datetime
from html import unescape
from bs4 import BeautifulSoup

# 添加项目路径
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))


@dataclass
class ProcessedQuestion:
    """预处理后的题目数据结构"""
    id: str
    content: str
    answer: str
    explanation: str
    full_text: str
    subject: str = "数学"
    difficulty: float = 0.5
    grade_id: int = 0
    question_type: int = 0
    knowledge_point_ids: List[int] = field(default_factory=list)
    source_tag: str = ""
    region: str = ""
    year: int = 0
    raw_content: str = ""
    raw_answer: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class TextCleaner:
    """文本清洗工具"""

    # LaTeX 公式模式
    LATEX_PATTERNS = [
        (r'\$\$([^$]+)\$\$', r'\1'),  # $$...$$
        (r'\$([^$]+)\$', r'\1'),       # $...$
        (r'\\frac\{([^}]*)\}\{([^}]*)\}', r'(\1)/(\2)'),  # 分数
        (r'\\sqrt\{([^}]*)\}', r'√(\1)'),  # 开方
        (r'\\sqrt\[([^\]]*)\]\{([^}]*)\}', r'\1√(\2)'),  # n次方根
        (r'\\left\{', r'{'),
        (r'\\right\}', r'}'),
        (r'\\left\(', r'('),
        (r'\\right\)', r')'),
        (r'\\left\[', r'['),
        (r'\\right\]', r']'),
        (r'\\begin\{[^}]*\}', r''),
        (r'\\end\{[^}]*\}', r''),
        (r'\\dfrac\{([^}]*)\}\{([^}]*)\}', r'(\1)/(\2)'),
        (r'\\times', r'×'),
        (r'\\div', r'÷'),
        (r'\\pm', r'±'),
        (r'\\mp', r'∓'),
        (r'\\le', r'≤'),
        (r'\\ge', r'≥'),
        (r'\\ne', r'≠'),
        (r'\\approx', r'≈'),
        (r'\\infty', r'∞'),
        (r'\\pi', r'π'),
        (r'\\alpha', r'α'),
        (r'\\beta', r'β'),
        (r'\\gamma', r'γ'),
        (r'\\delta', r'δ'),
        (r'\\theta', r'θ'),
        (r'\\lambda', r'λ'),
        (r'\\mu', r'μ'),
        (r'\\sigma', r'σ'),
        (r'\\omega', r'ω'),
        (r'\\cdot', r'·'),
        (r'\\ldots', r'...'),
        (r'\\cdots', r'...'),
        (r'\\vdots', r'⋮'),
        (r'\\quad', r' '),
        (r'\\qquad', r'  '),
        (r'\\text\{([^}]*)\}', r'\1'),
        (r'\\mathrm\{([^}]*)\}', r'\1'),
        (r'\\mathbf\{([^}]*)\}', r'\1'),
        (r'\\overline\{([^}]*)\}', r'\1'),
        (r'\\underline\{([^}]*)\}', r'\1'),
        (r'\\,', r' '),
        (r'\\;', r' '),
        (r'\\!', r''),
        (r'\\\\', r'\n'),
        (r'\\ ', r' '),
    ]

    @classmethod
    def clean_html(cls, text: str) -> str:
        """清洗HTML标签"""
        if not text:
            return ""

        # 先处理 HTML 实体
        text = unescape(text)

        # 处理 math-content span 标签，提取 ori-data 中的公式
        soup = BeautifulSoup(text, 'html.parser')

        # 处理 math-content 元素
        for math_span in soup.find_all('span', class_='math-content'):
            ori_data = math_span.get('ori-data', '') or math_span.get('data-math', '')
            if ori_data:
                math_span.replace_with(f'${ori_data}$')
            else:
                math_span.replace_with(math_span.get_text())

        # 处理图片标签，保留 alt 文本
        for img in soup.find_all('img'):
            alt_text = img.get('alt', '[图片]')
            img.replace_with(f'[图片:{alt_text}]' if alt_text else '[图片]')

        # 处理换行
        for br in soup.find_all('br'):
            br.replace_with('\n')

        # 获取纯文本
        text = soup.get_text(separator=' ')

        return text

    @classmethod
    def clean_latex(cls, text: str) -> str:
        """清洗LaTeX公式"""
        if not text:
            return ""

        for pattern, replacement in cls.LATEX_PATTERNS:
            text = re.sub(pattern, replacement, text)

        # 移除剩余的反斜杠命令
        text = re.sub(r'\\[a-zA-Z]+', '', text)

        # 移除剩余的花括号
        text = re.sub(r'\{|\}', '', text)

        return text

    @classmethod
    def normalize_whitespace(cls, text: str) -> str:
        """规范化空白字符"""
        if not text:
            return ""

        # 替换多个空白为单个空格
        text = re.sub(r'\s+', ' ', text)

        # 移除首尾空白
        text = text.strip()

        return text

    @classmethod
    def clean(cls, text: str) -> str:
        """完整的文本清洗流程"""
        if not text:
            return ""

        text = cls.clean_html(text)
        text = cls.clean_latex(text)
        text = cls.normalize_whitespace(text)

        return text


class Batch1Preprocessor:
    """第一批数据预处理器"""

    def __init__(self, input_file: str, output_dir: str):
        self.input_file = Path(input_file)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.cleaner = TextCleaner()

    def extract_source_fields(self, source: Dict[str, Any]) -> ProcessedQuestion:
        """从 _source 中提取字段"""
        # 提取原始文本
        stem_block = source.get('stem_block', {})
        answer_block = source.get('answer_block', {})
        explanation_block = source.get('explanation_block', {})

        raw_content = stem_block.get('text', '') if isinstance(stem_block, dict) else ''
        raw_answer = answer_block.get('text', '') if isinstance(answer_block, dict) else ''

        # 提取解析
        raw_explanation = ''
        if isinstance(explanation_block, dict):
            explanation = explanation_block.get('explanation', {})
            if isinstance(explanation, dict):
                raw_explanation = explanation.get('text', '')

        # 清洗文本
        content = self.cleaner.clean(raw_content)
        answer = self.cleaner.clean(raw_answer)
        explanation = self.cleaner.clean(raw_explanation)

        # 构建完整文本
        full_text_parts = [content]
        if answer:
            full_text_parts.append(answer)
        if explanation:
            full_text_parts.append(explanation)
        full_text = ' '.join(full_text_parts)

        # 提取ID
        question_id = source.get('haoweilai_question_id', '')
        if not question_id:
            question_id = f"{source.get('haoweilai_paper_id', 'unknown')}_{source.get('question_id', 0)}"

        return ProcessedQuestion(
            id=question_id,
            content=content,
            answer=answer,
            explanation=explanation,
            full_text=full_text,
            subject="数学",
            difficulty=source.get('difficulty', 0.5),
            grade_id=source.get('grade_id', 0),
            question_type=source.get('question_type', 0),
            knowledge_point_ids=source.get('knowledge_point_ids', []),
            source_tag=source.get('source_tag', ''),
            region=source.get('region', ''),
            year=source.get('year', 0),
            raw_content=raw_content,
            raw_answer=raw_answer
        )

    def process(self) -> List[Dict[str, Any]]:
        """处理整个文件"""
        questions = []
        error_count = 0

        print(f"开始处理文件: {self.input_file}")

        with open(self.input_file, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue

                try:
                    data = json.loads(line)
                    source = data.get('_source', {})

                    if not source:
                        continue

                    question = self.extract_source_fields(source)

                    # 跳过空内容
                    if not question.content.strip():
                        continue

                    questions.append(question.to_dict())

                    if line_num % 1000 == 0:
                        print(f"已处理 {line_num} 行, 有效题目: {len(questions)}")

                except json.JSONDecodeError as e:
                    error_count += 1
                    if error_count <= 5:
                        print(f"行 {line_num} JSON解析错误: {e}")
                except Exception as e:
                    error_count += 1
                    if error_count <= 5:
                        print(f"行 {line_num} 处理错误: {e}")

        print(f"\n处理完成!")
        print(f"- 总有效题目: {len(questions)}")
        print(f"- 错误数量: {error_count}")

        return questions

    def save(self, questions: List[Dict[str, Any]]) -> str:
        """保存处理后的数据"""
        output_file = self.output_dir / "batch1_index.json"

        output_data = {
            "metadata": {
                "source": str(self.input_file),
                "processed_at": datetime.now().isoformat(),
                "total_questions": len(questions),
                "subject": "数学"
            },
            "questions": questions
        }

        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)

        print(f"已保存到: {output_file}")
        return str(output_file)


def main():
    # 配置路径
    base_dir = Path("/Users/Zhuanz/Documents/questionbank_system")
    input_file = base_dir / "第一批入库" / "questions_from_papers_elasticdump_filled_final_1_retag.json"
    output_dir = base_dir / "question-deduplication-tool" / "data" / "processed"

    # 检查输入文件
    if not input_file.exists():
        print(f"错误: 输入文件不存在: {input_file}")
        sys.exit(1)

    # 创建预处理器并执行
    preprocessor = Batch1Preprocessor(str(input_file), str(output_dir))
    questions = preprocessor.process()

    # 保存结果
    output_path = preprocessor.save(questions)

    # 打印样例
    if questions:
        print("\n样例题目:")
        sample = questions[0]
        print(f"  ID: {sample['id']}")
        print(f"  内容: {sample['content'][:100]}...")
        print(f"  答案: {sample['answer'][:50]}..." if sample['answer'] else "  答案: (空)")


if __name__ == "__main__":
    main()
