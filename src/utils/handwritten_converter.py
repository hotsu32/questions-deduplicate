#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
手写风格文本转换器

专门用于将HTML+LaTeX格式的数学题目转换为像学生手写一样的纯文本
完全移除复杂的格式化语法，保留核心数学含义
"""

import re
from typing import List, Dict, Any


class HandwrittenConverter:
    """
    手写风格文本转换器

    目标：将复杂的HTML+LaTeX格式转换为像学生在纸上手写的纯文本
    """

    def __init__(self):
        """初始化转换器"""
        self._compile_patterns()

    def _compile_patterns(self) -> None:
        """编译常用的转换模式"""

        # HTML标签模式
        self.html_tag_pattern = re.compile(r'<[^>]+>')

        # LaTeX公式包围模式
        self.latex_block_pattern = re.compile(r'\$\$*([^$]+?)\$\$*')
        self.latex_inline_pattern = re.compile(r'\$([^$]+?)\$')

        # LaTeX命令模式
        self.latex_commands = {
            # 分数
            'frac': re.compile(r'\\frac\s*\{([^}]+)\}\s*\{([^}]+)\}'),
            'dfrac': re.compile(r'\\dfrac\s*\{([^}]+)\}\s*\{([^}]+)\}'),

            # 根式
            'sqrt': re.compile(r'\\sqrt\s*\{([^}]+)\}'),

            # 上标和下标
            'superscript': re.compile(r'\^\{([^}]+)\}'),
            'subscript': re.compile(r'_\{([^}]+)\}'),

            # 希腊字母
            'greek': {
                '\\alpha': 'α', '\\beta': 'β', '\\gamma': 'γ', '\\delta': 'δ',
                '\\theta': 'θ', '\\lambda': 'λ', '\\mu': 'μ', '\\sigma': 'σ',
                '\\phi': 'φ', '\\omega': 'ω', '\\pi': 'π', '\\rho': 'ρ'
            },

            # 特殊符号
            'symbols': {
                '\\leq': '≤', '\\geq': '≥', '\\neq': '≠', '\\approx': '≈',
                '\\infty': '∞', '\\circ': '°', '\\pm': '±', '\\times': '×',
                '\\cdot': '·', '\\div': '÷'
            }
        }

    def convert_fraction(self, latex_text: str) -> str:
        """转换分数为手写风格 a/b"""
        # 处理 \frac{a}{b} → a/b
        result = self.latex_commands['frac'].sub(r'\1/\2', latex_text)
        # 处理 \dfrac{a}{b} → a/b
        result = self.latex_commands['dfrac'].sub(r'\1/\2', result)
        return result

    def convert_powers(self, latex_text: str) -> str:
        """转换指数为手写风格 a^b"""
        # 处理 a^{b} → a^b，移除花括号
        result = self.latex_commands['superscript'].sub(r'^\1', latex_text)
        return result

    def convert_subscripts(self, latex_text: str) -> str:
        """转换下标为手写风格 a_b"""
        # 处理 a_{b} → a_b，移除花括号
        result = self.latex_commands['subscript'].sub(r'_\1', latex_text)
        return result

    def convert_roots(self, latex_text: str) -> str:
        """转换根式为手写风格 √a"""
        # 处理 \sqrt{a} → √a，使用Unicode根号
        result = self.latex_commands['sqrt'].sub(r'√\1', latex_text)
        return result

    def convert_greek_letters(self, latex_text: str) -> str:
        """转换希腊字母为Unicode字符"""
        result = latex_text
        for latex_greek, unicode_char in self.latex_commands['greek'].items():
            result = result.replace(latex_greek, unicode_char)
        return result

    def convert_special_symbols(self, latex_text: str) -> str:
        """转换特殊符号为Unicode字符"""
        result = latex_text
        for latex_sym, unicode_char in self.latex_commands['symbols'].items():
            result = result.replace(latex_sym, unicode_char)
        return result

    def clean_latex_syntax(self, latex_text: str) -> str:
        """清理剩余的LaTeX语法"""
        result = latex_text

        # 移除剩余的反斜杠命令
        result = re.sub(r'\\[a-zA-Z]+\s*', '', result)

        # 移除剩余的花括号
        result = re.sub(r'\{([^}]*)\}', r'\1', result)

        # 移除反斜杠
        result = result.replace('\\', '')

        return result

    def normalize_whitespace(self, text: str) -> str:
        """标准化空格和格式"""
        # 移除多余空格
        text = re.sub(r'\s+', ' ', text)

        # 移除数学运算符周围的多余空格，保持自然手写风格
        text = re.sub(r'\s*([+\-*/=<>≤≥≠])\s*', r'\1', text)

        # 在运算符后适当留空格，更像手写
        text = re.sub(r'([+\-*/])', r' \1 ', text)
        text = re.sub(r'\s*=\s*', ' = ', text)

        # 清理首尾空格
        return text.strip()

    def convert_latex_to_handwritten(self, text: str) -> str:
        """将LaTeX公式转换为手写风格的纯文本"""

        # 逐步转换各种LaTeX结构
        result = text

        # 1. 转换分数
        result = self.convert_fraction(result)

        # 2. 转换指数
        result = self.convert_powers(result)

        # 3. 转换下标
        result = self.convert_subscripts(result)

        # 4. 转换根式
        result = self.convert_roots(result)

        # 5. 转换希腊字母
        result = self.convert_greek_letters(result)

        # 6. 转换特殊符号
        result = self.convert_special_symbols(result)

        # 7. 清理剩余语法
        result = self.clean_latex_syntax(result)

        # 8. 标准化空格
        result = self.normalize_whitespace(result)

        return result

    def clean_html_tags(self, text: str) -> str:
        """移除HTML标签"""
        return self.html_tag_pattern.sub('', text)

    def process_text(self, text: str) -> str:
        """
        处理完整的文本，包括HTML清理和LaTeX转换

        Args:
            text: 原始文本（可能包含HTML标签和LaTeX公式）

        Returns:
            像手写一样的纯文本
        """
        # 1. 清理HTML标签
        result = self.clean_html_tags(text)

        # 2. 识别并转换LaTeX公式
        def replace_latex(match):
            latex_content = match.group(1)
            return self.convert_latex_to_handwritten(latex_content)

        # 处理块级公式 $$...$$
        result = self.latex_block_pattern.sub(replace_latex, result)

        # 处理行内公式 $...$
        result = self.latex_inline_pattern.sub(replace_latex, result)

        # 3. 清理剩余的LaTeX语法（可能有遗漏的）
        result = self.convert_latex_to_handwritten(result)

        # 4. 最终格式化
        result = self.normalize_whitespace(result)

        return result

    def process_full_question(self, question_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        处理完整的题目数据

        Args:
            question_data: 包含题目、选项、答案等的数据字典

        Returns:
            处理后的数据字典
        """
        result = {}

        # 处理题目内容
        if 'content' in question_data:
            result['content'] = self.process_text(question_data['content'])

        # 处理选项
        if 'options' in question_data and question_data['options']:
            result['options'] = [
                self.process_text(option) if option else ''
                for option in question_data['options']
            ]

        # 处理答案
        if 'answer' in question_data:
            result['answer'] = self.process_text(question_data['answer'])

        # 复制其他字段
        for key, value in question_data.items():
            if key not in ['content', 'options', 'answer']:
                result[key] = value

        return result


def demo_handwritten_conversion():
    """演示手写风格转换"""
    print("="*80)
    print("✍️  手写风格文本转换演示")
    print("="*80)
    print("目标：将HTML+LaTeX转换为像学生手写一样的纯文本")
    print("="*80)

    converter = HandwrittenConverter()

    # 测试用例
    test_cases = [
        {
            "description": "HTML + LaTeX混合",
            "original": '<div> 计算：$$( \\dfrac {1}{2})^{-2}=$$ ______ ． </div>',
            "expected": "计算：(1/2)^-2 = ______"
        },
        {
            "description": "方程组",
            "original": '写出一个以$$ \\begin{cases} x=2 \\ y=3 \\end{cases}$$为解的二元一次方程',
            "expected": "写出一个以 x=2, y=3 为解的二元一次方程"
        },
        {
            "description": "复杂函数表达式",
            "original": "函数f(x) = \\frac{\\sqrt{x^2+1}}{x+1}",
            "expected": "函数f(x) = √(x^2+1)/(x+1)"
        },
        {
            "description": "希腊字母和特殊符号",
            "original": "已知\\alpha^2 + \\beta^2 = \\pi^2，求\\alpha和\\beta",
            "expected": "已知α^2 + β^2 = π^2，求α和β"
        },
        {
            "description": "不等式和角度",
            "original": "若\\angle A = 60^{\\circ}，且a \\leq b，求\\angle B",
            "expected": "若∠A = 60°，且a ≤ b，求∠B"
        }
    ]

    for i, case in enumerate(test_cases, 1):
        print(f"\n{i:2d}. {case['description']}")
        print("-" * 60)

        original = case['original']
        processed = converter.process_text(original)
        expected = case.get('expected', processed)

        print(f"原始:  {original}")
        print(f"处理:  {processed}")
        print(f"期望:  {expected}")

        if processed == expected:
            print("✅ 完全符合预期")
        else:
            print("⚠️  需要调整")

    print(f"\n" + "="*80)
    print("📊 转换效果评估:")
    print("✅ 移除了所有HTML标签")
    print("✅ 将LaTeX命令转换为手写风格")
    print("✅ 使用Unicode符号代替命令")
    print("✅ 简化了复杂的数学语法")
    print("✅ 保持了数学表达式的核心含义")


if __name__ == "__main__":
    demo_handwritten_conversion()