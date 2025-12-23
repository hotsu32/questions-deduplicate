"""
文本处理器

专注于将HTML+LaTeX格式的数学题目转换为像学生手写一样的纯文本。
彻底清理格式化语法，保留核心含义，输出接近手写的纯文本格式。
"""

import re
import html
import unicodedata
from typing import List, Optional, Tuple, Dict, Any
try:
    import jieba
except ImportError:  # pragma: no cover
    jieba = None
from bs4 import BeautifulSoup
import string
from config.preprocessing import TextProcessingConfig


class TextProcessor:
    """文本处理器"""

    def __init__(self, config: Optional[TextProcessingConfig] = None):
        """
        初始化文本处理器

        Args:
            config: 文本处理配置
        """
        self.config = config or TextProcessingConfig()

        # 编译正则表达式
        self._compile_patterns()

    def _compile_patterns(self) -> None:
        """编译常用的正则表达式模式"""
        # HTML标签模式
        self.html_tag_pattern = re.compile(r'<[^>]+>')

        # 特殊字符模式
        self.special_char_pattern = re.compile(r'[^\w\s\u4e00-\u9fff]')

        # 多个空白字符模式
        self.whitespace_pattern = re.compile(r'\s+')

        # URL模式
        self.url_pattern = re.compile(r'https?://[^\s<>"\'\(\)]+')

    def clean_html_content(self, html_content: str) -> str:
        """
        清理HTML内容

        Args:
            html_content: HTML格式的内容

        Returns:
            清洗后的纯文本
        """
        if not html_content:
            return ""

        try:
            if self.config.remove_html_tags:
                if self.config.keep_html_structure:
                    # 保留部分HTML结构的处理
                    soup = BeautifulSoup(html_content, 'html.parser')
                    for tag in soup.find_all():
                        if tag.name not in self.config.allowed_html_tags:
                            tag.decompose()
                    cleaned = str(soup)
                else:
                    # 完全移除HTML标签
                    cleaned = self.html_tag_pattern.sub('', html_content)
            else:
                cleaned = html_content

            # HTML解码
            cleaned = html.unescape(cleaned)

            return cleaned

        except Exception as e:
            # 如果HTML解析失败，返回原始内容
            return html_content

    def normalize_whitespace(self, text: str) -> str:
        """
        标准化空白字符

        Args:
            text: 输入文本

        Returns:
            标准化后的文本
        """
        if not text:
            return ""

        # 先标准化空白字符（将换行符、制表符等转换为空格）
        if self.config.normalize_whitespace:
            # 将换行符和制表符转换为单个空格，但保留现有的空格数量
            text = re.sub(r'[\n\r\t]+', ' ', text)

        # 移除多余的空白字符（但保留词间的基本分隔）
        if self.config.remove_whitespace:
            # 使用split和join方法来确保单个空格分隔
            words = text.split()
            text = ' '.join(words)

        # 清理首尾空白（无论哪个配置都需要）
        return text.strip()

    def remove_special_characters(self, text: str) -> str:
        """
        移除特殊字符

        Args:
            text: 输入文本

        Returns:
            处理后的文本
        """
        if not text or not self.config.remove_special_chars:
            return text

        # 移除控制字符和特殊符号，保留中英文、数字、基本标点
        # 但保留数学相关的符号
        special_chars_to_keep = set('+=-*/()[]{}<>.,!?;:')

        result_chars = []
        for char in text:
            # 保留中文字符
            if '\u4e00' <= char <= '\u9fff':
                result_chars.append(char)
            # 保留数学符号（优先级高于基本标点）
            elif char in special_chars_to_keep:
                result_chars.append(char)
            # 保留英文字符
            elif char.isascii() and char.isalnum():
                result_chars.append(char)
            # 保留基本标点（仅保留特定标点，不使用string.punctuation）
            elif char in '.,!?;:':
                result_chars.append(char)
            # 保留数字
            elif char.isdigit():
                result_chars.append(char)
            # 其他情况（是否保留取决于配置）
            elif not self.config.remove_special_chars:
                result_chars.append(char)

        return ''.join(result_chars)

    def extract_text_content(self, raw_content: Dict[str, str]) -> str:
        """
        从原始内容结构中提取文本

        Args:
            raw_content: 原始内容字典（如question_info.raw_content）

        Returns:
            提取的纯文本内容
        """
        if not raw_content:
            return ""

        text_parts = []

        # 提取标题
        title = raw_content.get('title', '')
        if title:
            title = self.clean_html_content(title)
            text_parts.append(title)

        # 提取选项（选择题使用）
        for option_key in ['option_a', 'option_b', 'option_c', 'option_d', 'option_e']:
            option = raw_content.get(option_key, '')
            if option:
                option = self.clean_html_content(option)
                text_parts.append(option)

        # 提取答案字段
        answer1 = raw_content.get('answer1', '')
        if answer1:
            answer1 = self.clean_html_content(answer1)
            text_parts.append(answer1)

        # 如果有其他可能的文本字段，也可以在这里提取
        # ...

        return ' '.join(filter(None, text_parts))

    def tokenize(self, text: str) -> List[str]:
        """
        文本分词

        Args:
            text: 输入文本

        Returns:
            分词结果列表
        """
        if not text or not self.config.tokenize:
            return []

        tokens = []

        if jieba is not None:
            words = jieba.cut(text)
        else:
            words = text.split()

        for word in words:
            word = word.strip()

            # 过滤停用词
            if word in self.config.stop_words:
                continue

            # 长度过滤
            if (len(word) < self.config.min_token_length or
                len(word) > self.config.max_token_length):
                continue

            # 添加到结果
            tokens.append(word)

        return tokens

    def clean_text(self, text: str, convert_to_handwritten: bool = True) -> str:
        """
        综合清洗文本 - 专注于手写风格输出

        Args:
            text: 输入文本
            convert_to_handwritten: 是否转换为手写风格（默认True）

        Returns:
            清洗后的手写风格文本
        """
        if not text:
            return ""

        # 1. HTML标签清洗
        cleaned_text = self.clean_html_content(text)

        # 2. 如果需要转换为手写风格，使用简单的LaTeX转换
        if convert_to_handwritten:
            cleaned_text = self._convert_to_handwritten_style(cleaned_text)

        # 3. 空白字符标准化
        cleaned_text = self.normalize_whitespace(cleaned_text)

        # 4. 特殊字符处理（简化版本）
        if self.config.remove_special_chars:
            cleaned_text = self._clean_special_characters_for_handwriting(cleaned_text)

        return cleaned_text

    def _convert_to_handwritten_style(self, text: str) -> str:
        """
        将文本转换为手写风格（简化版本，配合FormulaProcessor使用）

        Args:
            text: 输入文本

        Returns:
            手写风格文本
        """
        result = text

        # 应用与FormulaProcessor相同的彻底清理
        result = self._final_handwritten_cleanup(result)

        return result

    def _final_handwritten_cleanup(self, text: str) -> str:
        """
        最终的手写风格清理 - 与FormulaProcessor保持一致

        Args:
            text: 处理后的文本

        Returns:
            完全手写风格的文本
        """
        result = text

        # 1. 移除所有美元符号 $ - 手写绝对不会有渲染符号
        result = result.replace('$', '')

        # 2. 修复角度表示 - 60^° -> 60°
        result = re.sub(r'(\d+)\s*\^\s*°', r'\1°', result)
        result = re.sub(r'(\d+)\^°', r'\1°', result)

        # 3. 处理简单的LaTeX模式
        simple_patterns = [
            # 简单分数模式
            (r'\\frac\s*\{([^}]+)\}\s*\{([^}]+)\}', r'\1/\2'),
            # 简单上标
            (r'\^\{([^}]+)\}', r'^\1'),
            # 简单下标
            (r'_\{([^}]+)\}', r'_\1'),
            # 简单根式
            (r'\\sqrt\s*\{([^}]+)\}', r'√\1'),
        ]

        for pattern, replacement in simple_patterns:
            result = re.sub(pattern, replacement, result)

        # 4. 替换常见的LaTeX符号
        symbol_replacements = {
            r'\\times': '×',
            r'\\div': '÷',
            r'\\cdot': '·',
            r'\\leq': '≤',
            r'\\geq': '≥',
            r'\\neq': '≠',
            r'\\pm': '±',
            r'\\infty': '∞',
        }

        for latex_sym, unicode_char in symbol_replacements.items():
            result = result.replace(latex_sym, unicode_char)

        # 5. 清理剩余的花括号和LaTeX命令
        result = re.sub(r'\{\s*\}', '', result)
        result = re.sub(r'\{\s*([^{}]+)\s*\}', r'\1', result)
        result = re.sub(r'\\[a-zA-Z]+\s*', '', result)
        result = result.replace('\\', '')

        # 6. 清理多余空格并标准化
        result = re.sub(r'\s+', ' ', result)
        result = result.strip()

        return result

    def _clean_special_characters_for_handwriting(self, text: str) -> str:
        """
        为手写风格清理特殊字符

        Args:
            text: 输入文本

        Returns:
            清理后的文本
        """
        result_chars = []
        for char in text:
            # 保留中文字符
            if '\u4e00' <= char <= '\u9fff':
                result_chars.append(char)
            # 保留英文字符和数字
            elif char.isalnum():
                result_chars.append(char)
            # 保留基本数学符号和标点
            elif char in '+=-*/()[]{}<>.,!?;:()×÷·°≤≥≠±∞√∑∫∂∇→←↔':
                result_chars.append(char)
            # 保留空格
            elif char.isspace():
                result_chars.append(' ')
            # 其他字符转换为最接近的表示或省略
            elif char in '"\'':
                result_chars.append('"')  # 统一引号
            # 其他情况跳过
            else:
                continue

        return ''.join(result_chars)

    def calculate_text_statistics(self, text: str) -> Dict[str, Any]:
        """
        计算文本统计信息

        Args:
            text: 文本内容

        Returns:
            统计信息字典
        """
        if not text:
            return {
                'length': 0,
                'chinese_char_count': 0,
                'english_char_count': 0,
                'digit_count': 0,
                'punctuation_count': 0,
                'chinese_ratio': 0.0
            }

        # 计算各类字符数量
        chinese_chars = len([c for c in text if '\u4e00' <= c <= '\u9fff'])
        english_chars = len([c for c in text if c.isascii() and c.isalpha()])
        digit_chars = len([c for c in text if c.isdigit()])
        punctuation_chars = len([c for c in text if c in string.punctuation])

        total_length = len(text)
        chinese_ratio = chinese_chars / total_length if total_length > 0 else 0

        return {
            'length': total_length,
            'chinese_char_count': chinese_chars,
            'english_char_count': english_chars,
            'digit_count': digit_chars,
            'punctuation_count': punctuation_chars,
            'chinese_ratio': chinese_ratio
        }

    def validate_text_quality(self, text: str) -> Tuple[bool, List[str]]:
        """
        验证文本质量

        Args:
            text: 要验证的文本

        Returns:
            (是否有效, 错误信息列表)
        """
        errors = []

        # 长度检查
        if len(text) < self.config.min_content_length:
            errors.append(f"文本长度不足：{len(text)} < {self.config.min_content_length}")

        # 中文字符比例检查
        stats = self.calculate_text_statistics(text)
        if stats['chinese_ratio'] < 0.1:  # 如果中文字符比例太低
            errors.append(f"中文字符比例过低：{stats['chinese_ratio']:.2%}")

        # 内容不为空检查
        if not text.strip():
            errors.append("文本内容为空")

        return len(errors) == 0, errors

    def process_raw_content(self, raw_content: Dict[str, str]) -> str:
        """
        处理原始内容数据

        Args:
            raw_content: 原始内容字典

        Returns:
        处理后的文本
        """
        # 提取文本内容
        text = self.extract_text_content(raw_content)

        # 清洗文本
        text = self.clean_text(text)

        return text

    def process_complete_text(self, content: str, answer: str) -> Tuple[str, str, List[str]]:
        """
        处理完整的题目文本（包括题目和答案）

        Args:
            content: 题目内容
            answer: 答案内容

        Returns:
            (处理后的题目, 处理后的答案, 分词列表)
        """
        # 清洗题目
        cleaned_content = self.clean_text(content)
        cleaned_answer = self.clean_text(answer)

        # 生成分词
        tokens = self.tokenize(cleaned_content + " " + cleaned_answer)

        return cleaned_content, cleaned_answer, tokens

    def __call__(self, raw_data: Dict[str, Any]) -> Dict[str, str]:
        """
        处理原始数据

        Args:
            raw_data: 原始题目数据

        Returns:
            处理后的文本字典
        """
        result = {}

        # 处理题目标题
        if 'question_info' in raw_data:
            result['content'] = self.process_raw_content(raw_data['question_info'].get('raw_content', {}))
        elif 'title' in raw_data:
            result['content'] = self.clean_text(raw_data['title'])

        # 处理答案
        if 'answer_info' in raw_data:
            answer_info = raw_data['answer_info']
            if isinstance(answer_info, dict):
                # 如果包含raw_content字段，则提取raw_content
                if 'raw_content' in answer_info:
                    result['answer'] = self.process_raw_content(answer_info['raw_content'])
                else:
                    result['answer'] = self.process_raw_content(answer_info)
            else:
                result['answer'] = str(answer_info)
        elif 'answer' in raw_data:
            result['answer'] = self.clean_text(raw_data['answer'])

        # 处理解析内容
        if 'solution_info' in raw_data:
            solutions = raw_data['solution_info']
            if solutions and isinstance(solutions, list):
                solution_texts = []
                for solution in solutions:
                    if isinstance(solution, dict):
                        solution_texts.append(solution.get('solution_info', ''))
                    elif isinstance(solution, str):
                        solution_texts.append(solution)
                result['solutions'] = ' '.join(filter(None, solution_texts))

        return result
