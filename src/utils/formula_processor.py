"""
LaTeX公式清理器

专门用于将HTML+LaTeX格式的数学题目转换为像学生手写一样的纯文本。
完全移除复杂的格式化语法，保留核心数学含义，不依赖SymPy等复杂解析。
"""

import re
import html
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass
from config.preprocessing import FormulaProcessingConfig


@dataclass
class FormulaInfo:
    """公式信息"""
    original_text: str           # 原始公式文本
    normalized_text: str         # 标准化后的文本（手写风格纯文本）
    formula_type: str            # 公式类型
    variables: List[str]         # 变量列表
    is_valid: bool              # 是否有效
    error_message: str = ""     # 错误信息
    complexity_score: float = 0.0  # 复杂度评分


class FormulaProcessor:
    """LaTeX公式清理器 - 转换为手写风格纯文本"""

    def __init__(self, config: Optional[FormulaProcessingConfig] = None):
        """
        初始化公式清理器

        Args:
            config: 公式处理配置
        """
        self.config = config or FormulaProcessingConfig()

        # 编译正则表达式模式
        self._compile_formula_patterns()

        # LaTeX符号和命令映射
        self._init_latex_mappings()

    def _compile_formula_patterns(self) -> None:
        """编译公式识别的正则表达式模式"""
        # LaTeX公式模式
        self.formula_patterns = [
            # 行内公式 \( ... \)
            (r'\\\((.*?)\\\)', 'inline_parentheses'),
            # 行内公式 $ ... $
            (r'\$([^$]+)\$', 'inline_dollar'),
            # 行间公式 \[ ... \]
            (r'\\\[(.*?)\\\]', 'display_brackets'),
            # 行间公式 $$ ... $$
            (r'\$\$([^$]+)\$\$', 'display_double_dollar'),
            # 环境公式 \begin{...} ... \end{...}
            (r'\\begin\{(equation|align|gather|multline|cases)\}(.*?)\\end\{\1\}', 'environment'),
        ]

        # 编译所有模式
        self.compiled_patterns = [
            (re.compile(pattern, re.DOTALL), formula_type)
            for pattern, formula_type in self.formula_patterns
        ]

    def _init_latex_mappings(self) -> None:
        """初始化LaTeX符号和命令映射 - 专注于手写风格转换"""
        # 希腊字母到Unicode的映射
        self.greek_letters = {
            r'\alpha': 'α', r'\beta': 'β', r'\gamma': 'γ', r'\delta': 'δ',
            r'\epsilon': 'ε', r'\zeta': 'ζ', r'\eta': 'η', r'\theta': 'θ',
            r'\iota': 'ι', r'\kappa': 'κ', r'\lambda': 'λ', r'\mu': 'μ',
            r'\nu': 'ν', r'\xi': 'ξ', r'\pi': 'π', r'\rho': 'ρ',
            r'\sigma': 'σ', r'\tau': 'τ', r'\upsilon': 'υ', r'\phi': 'φ',
            r'\chi': 'χ', r'\psi': 'ψ', r'\omega': 'ω',
            r'\Gamma': 'Γ', r'\Delta': 'Δ', r'\Theta': 'Θ', r'\Lambda': 'Λ',
            r'\Xi': 'Ξ', r'\Pi': 'Π', r'\Sigma': 'Σ', r'\Upsilon': 'Υ',
            r'\Phi': 'Φ', r'\Psi': 'Ψ', r'\Omega': 'Ω',
        }

        # 数学符号到Unicode的映射
        self.math_symbols = {
            r'\leq': '≤', r'\geq': '≥', r'\neq': '≠', r'\approx': '≈',
            r'\infty': '∞', r'\sum': '∑', r'\prod': '∏', r'\int': '∫',
            r'\partial': '∂', r'\nabla': '∇', r'\pm': '±', r'\mp': '∓',
            r'\times': '×', r'\div': '÷', r'\cdot': '·', r'\circ': '°',
            r'\rightarrow': '→', r'\leftarrow': '←',
            r'\leftrightarrow': '↔', r'\Rightarrow': '⇒', r'\Leftarrow': '⇐',
        }

        # LaTeX命令模式（正则表达式）
        self.latex_patterns = {
            # 分数 \frac{a}{b} → a/b
            'fraction': re.compile(r'\\frac\s*\{([^}]+)\}\s*\{([^}]+)\}'),
            'dfrac': re.compile(r'\\dfrac\s*\{([^}]+)\}\s*\{([^}]+)\}'),

            # 根式 \sqrt{a} → √a
            'sqrt': re.compile(r'\\sqrt\s*\{([^}]+)\}'),

            # 上标和下标
            'superscript': re.compile(r'\^\{([^}]+)\}'),
            'subscript': re.compile(r'_\{([^}]+)\}'),

            # 三角函数
            'trig': {
                'sin': re.compile(r'\\sin\s*\{([^}]+)\}'),
                'cos': re.compile(r'\\cos\s*\{([^}]+)\}'),
                'tan': re.compile(r'\\tan\s*\{([^}]+)\}'),
            },

            # 对数
            'log': re.compile(r'\\log\s*\{([^}]+)\}'),
            'ln': re.compile(r'\\ln\s*\{([^}]+)\}'),

            # 矩阵环境
            'cases_begin': re.compile(r'\\begin\s*\{\s*cases\s*\}'),
            'cases_end': re.compile(r'\\end\s*\{\s*cases\s*\}'),
        }

    def extract_formulas(self, text: str) -> List[FormulaInfo]:
        """
        从文本中提取所有数学公式

        Args:
            text: 输入文本

        Returns:
            公式信息列表
        """
        if not text or not self.config.enable_formula_extraction:
            return []

        formulas = []

        # 使用所有模式匹配公式
        for pattern, formula_type in self.compiled_patterns:
            matches = pattern.finditer(text)

            for match in matches:
                formula_text = match.group(1).strip()
                if formula_text:
                    formula_info = self._process_formula(formula_text, formula_type)
                    if formula_info:
                        formulas.append(formula_info)

        # 去重（基于标准化文本）
        unique_formulas = {}
        for formula in formulas:
            key = formula.normalized_text
            if key not in unique_formulas:
                unique_formulas[key] = formula

        return list(unique_formulas.values())

    def _process_formula(self, formula_text: str, formula_type: str) -> Optional[FormulaInfo]:
        """
        处理单个公式 - 转换为手写风格纯文本

        Args:
            formula_text: 公式文本
            formula_type: 公式类型

        Returns:
            处理后的公式信息
        """
        try:
            # HTML解码
            decoded_text = html.unescape(formula_text)

            # 转换为手写风格文本
            handwritten_text = self._convert_to_handwritten_style(decoded_text)

            # 提取变量（简单版本，不依赖SymPy）
            variables = self._extract_variables_simple(handwritten_text)

            # 计算复杂度（简化版本）
            complexity_score = self._calculate_complexity_simple(handwritten_text)

            return FormulaInfo(
                original_text=formula_text,
                normalized_text=handwritten_text,
                formula_type=formula_type,
                variables=variables,
                is_valid=True,
                complexity_score=complexity_score
            )

        except Exception as e:
            # 如果处理失败，返回原始文本
            return FormulaInfo(
                original_text=formula_text,
                normalized_text=formula_text,
                formula_type=formula_type,
                variables=[],
                is_valid=False,
                error_message=str(e)
            )

    def _convert_to_handwritten_style(self, latex_text: str) -> str:
        """
        将LaTeX文本转换为手写风格的纯文本

        Args:
            latex_text: LaTeX文本

        Returns:
            手写风格的纯文本
        """
        result = latex_text.strip()

        # 0. 优先处理复杂的嵌套结构，如 \overset{x=2}{y=3}
        def handle_overset(match):
            upper = match.group(1)  # 上标内容 (x=2)
            lower = match.group(2)  # 主体内容 (y=3)
            # 对于特殊的等号结构，保持LaTeX顺序：先上标内容，后主体内容
            if '=' in upper and '=' in lower:
                return f"{upper},{lower}"
            else:
                return f"{upper},{lower}"

        result = re.sub(r'\\overset\s*\{([^}]+)\}\s*\{([^}]+)\}', handle_overset, result)

        # 1. 处理分数 \frac{a}{b} → a/b
        result = self.latex_patterns['fraction'].sub(r'\1/\2', result)
        result = self.latex_patterns['dfrac'].sub(r'\1/\2', result)

        # 2. 处理根式 \sqrt{a} → √a
        result = self.latex_patterns['sqrt'].sub(r'√\1', result)

        # 3. 处理上标和下标
        result = self.latex_patterns['superscript'].sub(r'^\1', result)
        result = self.latex_patterns['subscript'].sub(r'_\1', result)

        # 4. 处理三角函数
        for func_name, pattern in self.latex_patterns['trig'].items():
            result = pattern.sub(f'{func_name}(\\1)', result)

        # 5. 处理对数
        result = self.latex_patterns['log'].sub(r'log(\1)', result)
        result = self.latex_patterns['ln'].sub(r'ln(\1)', result)

        # 6. 处理矩阵环境（如cases）- 更自然的方程组表示
        def handle_cases_environment(match):
            content = match.group(1)  # cases环境的内容
            # 按行分割并清理每一行
            lines = []
            for line in re.split(r'\\\\', content):
                line = line.strip()
                if line:
                    # 清理LaTeX命令
                    line = re.sub(r'\\[a-zA-Z]+\s*', '', line)
                    line = re.sub(r'\{([^}]*)\}', r'\1', line)
                    lines.append(line)

            # 用更自然的方式表示方程组：方程1，方程2
            return '，'.join(filter(None, lines))

        # 使用新的cases处理逻辑
        result = re.sub(
            r'\\begin\s*\{\s*cases\s*\}(.*?)\\end\s*\{\s*cases\s*\}',
            handle_cases_environment,
            result,
            flags=re.DOTALL
        )

        # 7. 替换希腊字母
        for latex_greek, greek_char in self.greek_letters.items():
            result = result.replace(latex_greek, greek_char)

        # 8. 替换数学符号
        for latex_sym, math_char in self.math_symbols.items():
            result = result.replace(latex_sym, math_char)

        # 9. 清理剩余的花括号
        result = re.sub(r'\{([^}]*)\}', r'\1', result)

        # 10. 移除剩余的LaTeX命令
        result = re.sub(r'\\[a-zA-Z]+\s*', '', result)

        # 11. 移除反斜杠
        result = result.replace('\\', '')

        # 12. 彻底的手写风格清理
        result = self._final_handwritten_cleanup(result)

        # 13. 标准化空格
        result = self._normalize_whitespace(result)

        return result

    def _final_handwritten_cleanup(self, text: str) -> str:
        """
        最终的手写风格清理 - 移除所有不符合手写习惯的内容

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
        result = re.sub(r'(\d+)\s*\^\s*\\degree', r'\1°', result)

        # 3. 修复常见的LaTeX残留模式
        problematic_patterns = [
            # 清理残留的花括号对
            (r'\{\s*\}', ''),
            (r'\{\s*([^{}]+)\s*\}', r'\1'),

            # 清理多余的空格和特殊字符组合
            (r'\s*\\\\\s*', ' '),  # 双反斜杠
            (r'\\\\', ' '),        # 双反斜杠

            # 修复上标下标格式
            (r'\^\s*\{\s*([^{}]+)\s*\}', r'^\1'),  # ^{abc} -> ^abc
            (r'_\s*\{\s*([^{}]+)\s*\}', r'_\1'),    # _{abc} -> _abc

            # 修复分数格式
            (r'\\\s*frac\s*\{\s*([^{}]+)\s*\}\s*\{\s*([^{}]+)\s*\}', r'\1/\2'),

            # 清理残留的LaTeX命令
            (r'\\[a-zA-Z]+\s*', ''),

            # 修复特殊符号格式
            (r'\\times\s*', '×'),
            (r'\\div\s*', '÷'),
            (r'\\cdot\s*', '·'),
            (r'\\pm\s*', '±'),
            (r'\\leq\s*', '≤'),
            (r'\\geq\s*', '≥'),
            (r'\\neq\s*', '≠'),
            (r'\\infty\s*', '∞'),
            (r'\\sqrt\s*\{\s*([^{}]+)\s*\}', r'√\1'),

            # 修复希腊字母
            (r'\\alpha\s*', 'α'),
            (r'\\beta\s*', 'β'),
            (r'\\gamma\s*', 'γ'),
            (r'\\delta\s*', 'δ'),
            (r'\\theta\s*', 'θ'),
            (r'\\pi\s*', 'π'),
            (r'\\sigma\s*', 'σ'),
            (r'\\phi\s*', 'φ'),
            (r'\\omega\s*', 'ω'),
        ]

        for pattern, replacement in problematic_patterns:
            result = re.sub(pattern, replacement, result)

        # 4. 移除所有剩余的反斜杠（但保留已转换的符号）
        result = re.sub(r'\\(?![a-zA-Z])', '', result)  # 不在字母前的反斜杠
        result = re.sub(r'\\[a-zA-Z]+', '', result)      # 剩余的LaTeX命令

        # 5. 清理多余空格
        result = re.sub(r'\s+', ' ', result)
        result = re.sub(r'\s*([=+\-*/×÷·<>()\[\]{}])\s*', r'\1', result)

        # 6. 在运算符周围适当留空格（手写习惯）
        result = re.sub(r'([×÷+=])', r' \1 ', result)
        result = re.sub(r'([+\-*/])', r' \1 ', result)

        return result.strip()

    def _normalize_whitespace(self, text: str) -> str:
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

    def normalize_formula(self, formula_text: str) -> str:
        """
        标准化公式文本（公共接口）- 转换为手写风格纯文本

        Args:
            formula_text: 原始公式文本

        Returns:
            标准化后的公式文本（手写风格纯文本）
        """
        return self._convert_to_handwritten_style(formula_text)

    def _extract_variables_simple(self, text: str) -> List[str]:
        """
        简单提取公式中的变量（不依赖SymPy）

        Args:
            text: 公式文本

        Returns:
            变量列表
        """
        # 提取单个字母变量（排除希腊字母）
        variables = re.findall(r'\b[a-zA-Z]\b', text)

        # 去重并排序
        return sorted(list(set(variables)))

    def _calculate_complexity_simple(self, text: str) -> float:
        """
        简化计算公式复杂度

        Args:
            text: 公式文本

        Returns:
            复杂度评分 (0-1)
        """
        complexity = 0.0

        # 基于文本长度
        text_length = len(text)
        complexity += min(text_length / 100, 0.3)

        # 基于特殊字符数量
        special_chars = len(re.findall(r'[+\-*/^=<>≠≤≥∫∑∏∂∇]', text))
        complexity += min(special_chars / 10, 0.3)

        # 基于函数调用
        functions = len(re.findall(r'(sqrt|sin|cos|tan|log|exp)', text))
        complexity += min(functions / 5, 0.2)

        # 基于分数和根式
        fractions = text.count('/')
        roots = text.count('√')
        complexity += min((fractions + roots) / 5, 0.2)

        return min(complexity, 1.0)

    def remove_formulas_from_text(self, text: str, replacement: str = "[公式]") -> str:
        """
        从文本中移除公式

        Args:
            text: 输入文本
            replacement: 替换文本

        Returns:
            移除公式后的文本
        """
        if not text:
            return ""

        processed_text = text

        # 使用所有模式移除公式
        for pattern, _ in self.compiled_patterns:
            processed_text = pattern.sub(replacement, processed_text)

        return processed_text

    def process_text_with_formulas(self, text: str) -> Tuple[str, List[FormulaInfo]]:
        """
        处理包含公式的文本，转换为手写风格

        Args:
            text: 输入文本

        Returns:
            (处理后的文本, 公式列表)
        """
        if not text:
            return "", []

        # 提取公式
        formulas = self.extract_formulas(text)

        # 替换公式为手写风格版本
        result_text = text

        for pattern, formula_type in self.compiled_patterns:
            def replace_match(match):
                formula_content = match.group(1)
                handwritten = self._convert_to_handwritten_style(formula_content)
                return handwritten

            result_text = pattern.sub(replace_match, result_text)

        # 清理HTML标签
        result_text = re.sub(r'<[^>]+>', '', result_text)

        # HTML解码
        result_text = html.unescape(result_text)

        # 标准化空格
        result_text = self._normalize_whitespace(result_text)

        return result_text, formulas

    def __call__(self, text: str) -> Tuple[List[FormulaInfo], str]:
        """
        处理文本，提取公式并返回清理后的文本

        Args:
            text: 输入文本

        Returns:
            (公式列表, 清理后的文本)
        """
        if not text or not self.config.enable_formula_extraction:
            return [], text

        # 处理文本并转换公式
        cleaned_text, formulas = self.process_text_with_formulas(text)

        return formulas, cleaned_text