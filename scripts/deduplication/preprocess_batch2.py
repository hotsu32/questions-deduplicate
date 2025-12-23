#!/usr/bin/env python3
"""
第二批入库数据预处理器

将题库系统原生格式的独立 JSON 文件转换为 BM25 查重可用的格式。
第二批数据包含多学科题目，会保留学科信息用于后续过滤。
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
from concurrent.futures import ThreadPoolExecutor, as_completed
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
    subject: str
    difficulty: int = 3
    grade_group: str = ""
    question_type: str = ""
    source: str = ""
    raw_content: str = ""
    raw_answer: str = ""
    original_file: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class TextCleaner:
    """文本清洗工具"""

    # LaTeX 公式模式
    LATEX_PATTERNS = [
        (r'\$\$([^$]+)\$\$', r'\1'),
        (r'\$([^$]+)\$', r'\1'),
        (r'\\frac\{([^}]*)\}\{([^}]*)\}', r'(\1)/(\2)'),
        (r'\\dfrac\{([^}]*)\}\{([^}]*)\}', r'(\1)/(\2)'),
        (r'\\sqrt\{([^}]*)\}', r'√(\1)'),
        (r'\\sqrt\[([^\]]*)\]\{([^}]*)\}', r'\1√(\2)'),
        (r'\\overset\\frown\{([^}]*)\}', r'⌒\1'),
        (r'\\left\{', r'{'),
        (r'\\right\}', r'}'),
        (r'\\left\(', r'('),
        (r'\\right\)', r')'),
        (r'\\left\[', r'['),
        (r'\\right\]', r']'),
        (r'\\begin\{[^}]*\}', r''),
        (r'\\end\{[^}]*\}', r''),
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
        (r'\\circ', r'°'),
        (r'\\angle', r'∠'),
        (r'\\triangle', r'△'),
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
        (r'&there4;', r'∴'),
        (r'&radic;', r'√'),
    ]

    @classmethod
    def clean_html(cls, text: str) -> str:
        """清洗HTML标签"""
        if not text:
            return ""

        # 先处理 HTML 实体
        text = unescape(text)

        # 使用 BeautifulSoup 解析
        soup = BeautifulSoup(text, 'html.parser')

        # 处理图片标签
        for img in soup.find_all('img'):
            alt_text = img.get('alt', '')
            img.replace_with(f'[图片]' if not alt_text else f'[图片:{alt_text}]')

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


class Batch2Preprocessor:
    """第二批数据预处理器"""

    def __init__(self, input_dir: str, output_dir: str, max_workers: int = 8):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.cleaner = TextCleaner()
        self.max_workers = max_workers

    def extract_answer(self, data: Dict[str, Any]) -> str:
        """从多种格式中提取答案"""
        answers = []

        # 从 blankAnswer 提取
        blank_answer = data.get('blankAnswer', {})
        if blank_answer and isinstance(blank_answer, dict):
            answer_list = blank_answer.get('answer', [])
            if isinstance(answer_list, list):
                for item in answer_list:
                    if isinstance(item, dict):
                        contents = item.get('content', [])
                        if isinstance(contents, list):
                            for c in contents:
                                if isinstance(c, dict) and 'content' in c:
                                    answers.append(str(c['content']))
                                elif isinstance(c, str):
                                    answers.append(c)

        # 从 blankInteraction 提取
        blank_interaction = data.get('blankInteraction', [])
        if isinstance(blank_interaction, list):
            for item in blank_interaction:
                if isinstance(item, dict):
                    contents = item.get('content', [])
                    if isinstance(contents, list):
                        for c in contents:
                            if isinstance(c, str):
                                answers.append(c)

        # 从 answer 字段提取
        answer_field = data.get('answer', [])
        if isinstance(answer_field, list):
            for item in answer_field:
                if isinstance(item, list):
                    answers.extend([str(x) for x in item if x])
                elif isinstance(item, str):
                    answers.append(item)

        # 从 normalAnswer 字段提取
        normal_answer = data.get('normalAnswer', [])
        if isinstance(normal_answer, list):
            for item in normal_answer:
                if isinstance(item, list):
                    answers.extend([str(x) for x in item if x])
                elif isinstance(item, str):
                    answers.append(item)

        # 从 answerOptionList 提取（选择题）
        option_list = data.get('answerOptionList', [])
        if isinstance(option_list, list):
            for opt in option_list:
                if isinstance(opt, dict):
                    if opt.get('correct'):
                        label = opt.get('label', '')
                        if label:
                            answers.append(label)

        return ' '.join(set(answers))

    def extract_explanation(self, data: Dict[str, Any]) -> str:
        """提取解析"""
        explanations = []

        # 从 analysis 字段提取
        analysis = data.get('analysis', [])
        if isinstance(analysis, list):
            explanations.extend([str(a) for a in analysis if a])
        elif isinstance(analysis, str):
            explanations.append(analysis)

        # 从 optionAnalysisList 提取
        option_analysis = data.get('optionAnalysisList', [])
        if isinstance(option_analysis, list):
            for item in option_analysis:
                if isinstance(item, dict):
                    analysis_list = item.get('analysis', [])
                    if isinstance(analysis_list, list):
                        explanations.extend([str(a) for a in analysis_list if a])

        return ' '.join(explanations)

    def extract_source(self, data: Dict[str, Any]) -> str:
        """提取来源信息"""
        sources = data.get('queSource', [])
        if isinstance(sources, list) and sources:
            return str(sources[0])
        return ""

    def process_file(self, file_path: Path) -> Optional[Dict[str, Any]]:
        """处理单个文件"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            # 提取基础信息
            que_id = data.get('queId', '')
            if not que_id:
                que_id = file_path.stem

            raw_content = data.get('content', '')
            subject = data.get('subjectName', '未知')

            # 提取答案和解析
            raw_answer = self.extract_answer(data)
            raw_explanation = self.extract_explanation(data)

            # 清洗文本
            content = self.cleaner.clean(raw_content)
            answer = self.cleaner.clean(raw_answer)
            explanation = self.cleaner.clean(raw_explanation)

            # 跳过空内容
            if not content.strip():
                return None

            # 构建完整文本
            full_text_parts = [content]
            if answer:
                full_text_parts.append(answer)
            if explanation:
                full_text_parts.append(explanation)
            full_text = ' '.join(full_text_parts)

            question = ProcessedQuestion(
                id=que_id,
                content=content,
                answer=answer,
                explanation=explanation,
                full_text=full_text,
                subject=subject,
                difficulty=data.get('difficulty', 3),
                grade_group=data.get('gradeGroupName', ''),
                question_type=data.get('writtenQuesTypeName', '') or data.get('logicQuesTypeName', ''),
                source=self.extract_source(data),
                raw_content=raw_content,
                raw_answer=raw_answer,
                original_file=file_path.name
            )

            return question.to_dict()

        except json.JSONDecodeError:
            return None
        except Exception as e:
            return None

    def process(self) -> List[Dict[str, Any]]:
        """处理所有文件"""
        questions = []
        math_count = 0
        non_math_count = 0
        error_count = 0

        # 获取所有 JSON 文件
        json_files = list(self.input_dir.glob('*.json'))
        total_files = len(json_files)

        print(f"开始处理目录: {self.input_dir}")
        print(f"发现 {total_files} 个 JSON 文件")
        print(f"使用 {self.max_workers} 个工作线程")

        # 使用线程池并行处理
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {executor.submit(self.process_file, f): f for f in json_files}

            processed = 0
            for future in as_completed(futures):
                processed += 1
                result = future.result()

                if result:
                    questions.append(result)
                    if result['subject'] == '数学':
                        math_count += 1
                    else:
                        non_math_count += 1
                else:
                    error_count += 1

                if processed % 5000 == 0:
                    print(f"已处理 {processed}/{total_files} 文件, "
                          f"有效: {len(questions)} (数学: {math_count}, 其他: {non_math_count})")

        print(f"\n处理完成!")
        print(f"- 总有效题目: {len(questions)}")
        print(f"  - 数学题: {math_count}")
        print(f"  - 其他学科: {non_math_count}")
        print(f"- 无效/错误: {error_count}")

        return questions

    def save(self, questions: List[Dict[str, Any]]) -> str:
        """保存处理后的数据"""
        output_file = self.output_dir / "batch2_queries.json"

        # 统计学科分布
        subject_counts = {}
        for q in questions:
            subject = q.get('subject', '未知')
            subject_counts[subject] = subject_counts.get(subject, 0) + 1

        output_data = {
            "metadata": {
                "source": str(self.input_dir),
                "processed_at": datetime.now().isoformat(),
                "total_questions": len(questions),
                "subject_distribution": subject_counts
            },
            "questions": questions
        }

        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)

        print(f"已保存到: {output_file}")
        print(f"\n学科分布:")
        for subject, count in sorted(subject_counts.items(), key=lambda x: -x[1]):
            print(f"  - {subject}: {count}")

        return str(output_file)


def main():
    # 配置路径
    base_dir = Path("/Users/Zhuanz/Documents/questionbank_system")
    input_dir = base_dir / "第二批入库"
    output_dir = base_dir / "question-deduplication-tool" / "data" / "processed"

    # 检查输入目录
    if not input_dir.exists():
        print(f"错误: 输入目录不存在: {input_dir}")
        sys.exit(1)

    # 创建预处理器并执行
    preprocessor = Batch2Preprocessor(str(input_dir), str(output_dir), max_workers=8)
    questions = preprocessor.process()

    # 保存结果
    output_path = preprocessor.save(questions)

    # 打印样例
    if questions:
        # 打印一道数学题样例
        math_samples = [q for q in questions if q['subject'] == '数学']
        if math_samples:
            print("\n数学题样例:")
            sample = math_samples[0]
            print(f"  ID: {sample['id']}")
            print(f"  内容: {sample['content'][:100]}...")
            print(f"  答案: {sample['answer'][:50]}..." if sample['answer'] else "  答案: (空)")


if __name__ == "__main__":
    main()
