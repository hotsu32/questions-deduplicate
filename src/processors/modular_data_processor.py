"""
模块化数据处理器

统一处理题目数据的预处理，整合文本处理、公式处理等功能。
支持可配置的预处理流水线。
"""

import logging
from typing import Dict, List, Any, Optional, Tuple, Union
from datetime import datetime
from pathlib import Path

from ..models.question import BaseProcessedQuestion, QuestionType, DifficultyLevel, GradeBand
from ..config.preprocessing import PreprocessingConfig
from ..utils.text_processor import TextProcessor
from ..utils.formula_processor import FormulaProcessor, FormulaInfo

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModularDataProcessor:
    """模块化数据处理器"""

    def __init__(self, config: Optional[PreprocessingConfig] = None):
        """
        初始化数据处理器

        Args:
            config: 预处理配置
        """
        self.config = config or PreprocessingConfig()

        # 初始化各个处理器
        self._init_processors()

        # 处理统计信息
        self.stats = {
            'total_processed': 0,
            'successful_processed': 0,
            'failed_processed': 0,
            'processing_errors': []
        }

    def _init_processors(self) -> None:
        """初始化各个处理器"""
        # 文本处理器
        self.text_processor = TextProcessor(self.config.text_config)

        # 公式处理器
        if self.config.enable_formula_processing:
            self.formula_processor = FormulaProcessor(self.config.formula_config)
        else:
            self.formula_processor = None

        # 图片处理器（预留）
        # if self.config.enable_image_processing:
        #     self.image_processor = ImageProcessor(self.config.image_config)

    def process_raw_question(self, raw_data: Dict[str, Any]) -> Optional[BaseProcessedQuestion]:
        """
        处理原始题目数据

        Args:
            raw_data: 原始题目数据（1.json格式）

        Returns:
            处理后的题目对象或None
        """
        try:
            self.stats['total_processed'] += 1

            # 提取基本信息
            question_id = self._extract_question_id(raw_data)
            if not question_id:
                raise ValueError("无法提取题目ID")

            # 处理题目内容
            content, answer, solutions = self._extract_question_content(raw_data)

            # 提取和处理公式
            formulas = self._process_formulas(content, answer, solutions)

            # 生成完整文本
            full_text = self._build_full_text(content, answer, solutions, formulas)

            # 提取元数据
            metadata = self._extract_metadata(raw_data)

            # 创建处理后的题目对象
            processed_question = BaseProcessedQuestion(
                id=question_id,
                content=content,
                answer=answer,
                full_text=full_text,
                **metadata
            )

            # 添加公式相关信息
            if formulas:
                processed_question.has_formula = True
                processed_question.formula_expressions = [f.original_text for f in formulas if f.is_valid]
                processed_question.formula_count = len([f for f in formulas if f.is_valid])

            # 生成文本哈希
            processed_question.text_hash = self._generate_text_hash(full_text)

            # 设置处理信息
            processed_question.processing_version = "1.0.0"
            processed_question.processor_config = self.config.to_dict()

            self.stats['successful_processed'] += 1
            return processed_question

        except Exception as e:
            error_msg = f"处理题目失败: {str(e)}"
            logger.error(error_msg)
            self.stats['processing_errors'].append(error_msg)
            self.stats['failed_processed'] += 1
            return None

    def _extract_question_id(self, raw_data: Dict[str, Any]) -> Optional[str]:
        """提取题目ID"""
        # 尝试从不同字段提取ID
        id_fields = ['id', 'question_id', '_id', 'guid']

        for field in id_fields:
            if field in raw_data and raw_data[field]:
                return str(raw_data[field])

        # 如果没有明确的ID字段，生成一个
        content = self._get_content_for_id_generation(raw_data)
        if content:
            import hashlib
            return hashlib.md5(content.encode()).hexdigest()[:16]

        return None

    def _get_content_for_id_generation(self, raw_data: Dict[str, Any]) -> Optional[str]:
        """获取用于生成ID的内容"""
        # 尝试从题目信息中获取内容
        if 'question_info' in raw_data:
            question_info = raw_data['question_info']
            if isinstance(question_info, dict):
                raw_content = question_info.get('raw_content', {})
                if isinstance(raw_content, dict):
                    return raw_content.get('title', '')

        # 直接从其他字段获取
        content_fields = ['title', 'content', 'question', 'text']
        for field in content_fields:
            if field in raw_data and raw_data[field]:
                return str(raw_data[field])

        return None

    def _extract_question_content(self, raw_data: Dict[str, Any]) -> Tuple[str, str, List[str]]:
        """提取题目内容、答案和解析 - 专注于手写风格输出"""
        content = ""
        answer = ""
        solutions = []

        # 处理题目信息
        if 'question_info' in raw_data:
            question_info = raw_data['question_info']
            if isinstance(question_info, dict):
                # 提取原始文本内容
                raw_content = question_info.get('raw_content', {})
                content = self._process_content_to_handwritten(raw_content)

        # 处理答案信息
        if 'answer_info' in raw_data:
            answer_info = raw_data['answer_info']
            if isinstance(answer_info, dict):
                # 提取原始答案内容
                raw_content = answer_info.get('raw_content', '')
                if isinstance(raw_content, str):
                    answer = self._process_text_to_handwritten(raw_content)
                else:
                    answer = self._process_content_to_handwritten(raw_content)
            elif isinstance(answer_info, str):
                answer = self._process_text_to_handwritten(answer_info)

        # 处理解析信息
        if 'solution_info' in raw_data:
            solution_info = raw_data['solution_info']
            if isinstance(solution_info, list):
                for solution in solution_info:
                    if isinstance(solution, dict):
                        solution_text = solution.get('solution_info', '')
                        if solution_text:
                            solutions.append(self._process_text_to_handwritten(solution_text))
                    elif isinstance(solution, str):
                        solutions.append(self._process_text_to_handwritten(solution))
            elif isinstance(solution_info, str):
                solutions.append(self._process_text_to_handwritten(solution_info))

        return content, answer, solutions

    def _process_content_to_handwritten(self, raw_content: Union[Dict[str, Any], str]) -> str:
        """
        将原始内容处理为手写风格文本

        Args:
            raw_content: 原始内容字典或字符串

        Returns:
            手写风格文本
        """
        if not raw_content:
            return ""

        # 如果是字符串，直接处理
        if isinstance(raw_content, str):
            if self.formula_processor:
                processed_text, formulas = self.formula_processor.process_text_with_formulas(raw_content)
            else:
                processed_text = self.text_processor.clean_text(raw_content, convert_to_handwritten=True)
            return processed_text

        # 如果是字典，提取各部分
        if not isinstance(raw_content, dict):
            return ""

        # 提取文本部分
        text_parts = []

        # 提取标题
        title = raw_content.get('title', '')
        if title:
            text_parts.append(title)

        # 提取选项（选择题使用）
        for option_key in ['option_a', 'option_b', 'option_c', 'option_d', 'option_e']:
            option = raw_content.get(option_key, '')
            if option:
                text_parts.append(option)

        # 提取答案字段
        answer1 = raw_content.get('answer1', '')
        if answer1:
            text_parts.append(answer1)

        # 合并为单一文本
        combined_text = ' '.join(filter(None, text_parts))

        # 如果有公式处理器，优先使用它
        if self.formula_processor:
            processed_text, formulas = self.formula_processor.process_text_with_formulas(combined_text)
        else:
            # 否则使用文本处理器的手写风格转换
            processed_text = self.text_processor.clean_text(combined_text, convert_to_handwritten=True)

        # 确保最终的手写风格清理（移除所有$符号等）
        processed_text = self.text_processor._final_handwritten_cleanup(processed_text)

        return processed_text

    def _process_text_to_handwritten(self, text: str) -> str:
        """
        将文本处理为手写风格

        Args:
            text: 输入文本

        Returns:
            手写风格文本
        """
        if not text:
            return ""

        # 如果有公式处理器，优先使用它
        if self.formula_processor:
            processed_text, formulas = self.formula_processor.process_text_with_formulas(text)
        else:
            # 否则使用文本处理器
            processed_text = self.text_processor.clean_text(text, convert_to_handwritten=True)

        # 确保最终的手写风格清理（移除所有$符号等）
        processed_text = self.text_processor._final_handwritten_cleanup(processed_text)

        return processed_text

    def _process_formulas(self, content: str, answer: str, solutions: List[str]) -> List[FormulaInfo]:
        """处理所有文本中的公式"""
        if not self.formula_processor:
            return []

        all_formulas = []

        # 处理题目内容中的公式
        content_formulas, _ = self.formula_processor(content)
        all_formulas.extend(content_formulas)

        # 处理答案中的公式
        answer_formulas, _ = self.formula_processor(answer)
        all_formulas.extend(answer_formulas)

        # 处理解析中的公式
        for solution in solutions:
            solution_formulas, _ = self.formula_processor(solution)
            all_formulas.extend(solution_formulas)

        return all_formulas

    def _build_full_text(self, content: str, answer: str, solutions: List[str], formulas: List[FormulaInfo]) -> str:
        """构建用于文本查重的完整文本"""
        text_parts = [content, answer]

        # 添加解析内容
        if solutions and self.config.include_solutions_in_text:
            text_parts.extend(solutions)

        # 添加公式文本（如果配置允许）
        if formulas and self.config.include_formulas_in_text:
            formula_texts = [f.normalized_text for f in formulas if f.is_valid]
            text_parts.extend(formula_texts)

        return ' '.join(filter(None, text_parts))

    def _extract_metadata(self, raw_data: Dict[str, Any]) -> Dict[str, Any]:
        """提取题目元数据"""
        metadata = {}

        # 基本元数据
        metadata_fields = {
            'type': QuestionType.UNKNOWN,
            'difficulty': DifficultyLevel.UNKNOWN,
            'grade': '',
            'grade_band': GradeBand.UNKNOWN,
            'course': '',
            'knowledge_point': '',
            'exam_point': '',
            'chapter': '',
            'edition': ''
        }

        for field, default_value in metadata_fields.items():
            if field in raw_data:
                raw_value = raw_data[field]
                # Convert string types to enums
                if field == 'type':
                    metadata[field] = self._convert_question_type(raw_value)
                elif field == 'difficulty':
                    metadata[field] = self._convert_difficulty_level(raw_value)
                elif field == 'grade':
                    metadata[field] = raw_value
                    # Auto-detect grade band from grade
                    metadata['grade_band'] = self._detect_grade_band(raw_value)
                else:
                    metadata[field] = raw_value
            else:
                metadata[field] = default_value

        # 处理选项（选择题）
        if 'question_info' in raw_data:
            question_info = raw_data['question_info']
            if isinstance(question_info, dict):
                raw_content = question_info.get('raw_content', {})
                if isinstance(raw_content, dict):
                    options = []
                    option_fields = ['option_a', 'option_b', 'option_c', 'option_d', 'option_e']
                    for option_field in option_fields:
                        option_text = raw_content.get(option_field, '')
                        if option_text:
                            # 清洗选项文本
                            cleaned_option = self.text_processor.clean_text(option_text)
                            options.append(cleaned_option)
                    metadata['options'] = options

        # 保留原始信息
        metadata['raw_title'] = content if 'content' in metadata else raw_data.get('title', '')
        metadata['raw_answer'] = answer if 'answer' in metadata else ''

        return metadata

    def _convert_question_type(self, type_str: str) -> 'QuestionType':
        """转换题目类型字符串为枚举"""
        type_mapping = {
            '选择题': QuestionType.MULTIPLE_CHOICE,
            '判断题': QuestionType.TRUE_FALSE,
            '填空题': QuestionType.FILL_BLANK,
            '计算题': QuestionType.CALCULATION,
            '解答题': QuestionType.ESSAY,
        }
        return type_mapping.get(type_str, QuestionType.UNKNOWN)

    def _convert_difficulty_level(self, difficulty_str: str) -> 'DifficultyLevel':
        """转换难度等级字符串为枚举"""
        difficulty_mapping = {
            '容易': DifficultyLevel.EASY,
            '简单': DifficultyLevel.EASY,
            '一般': DifficultyLevel.MEDIUM,
            '中等': DifficultyLevel.MEDIUM,
            '困难': DifficultyLevel.HARD,
            '难': DifficultyLevel.HARD,
        }
        return difficulty_mapping.get(difficulty_str, DifficultyLevel.UNKNOWN)

    def _detect_grade_band(self, grade: str) -> 'GradeBand':
        """根据年级信息检测学段"""
        grade = grade.lower()
        if '小学' in grade or any(f'一年级' in g for g in [grade]) or any(f'二年级' in g for g in [grade]) or any(f'三年级' in g for g in [grade]) or any(f'四年级' in g for g in [grade]) or any(f'五年级' in g for g in [grade]) or any(f'六年级' in g for g in [grade]):
            return GradeBand.PRIMARY
        elif '初中' in grade or any(f'七年级' in g for g in [grade]) or any(f'八年级' in g for g in [grade]) or any(f'九年级' in g for g in [grade]):
            return GradeBand.MIDDLE
        elif '高中' in grade or any(f'高一' in g for g in [grade]) or any(f'高二' in g for g in [grade]) or any(f'高三' in g for g in [grade]):
            return GradeBand.HIGH
        else:
            return GradeBand.UNKNOWN

    def _generate_text_hash(self, text: str) -> str:
        """生成文本哈希值"""
        import hashlib
        return hashlib.md5(text.encode()).hexdigest()

    def process_batch(self, raw_data_list: List[Dict[str, Any]]) -> List[BaseProcessedQuestion]:
        """
        批量处理题目数据

        Args:
            raw_data_list: 原始题目数据列表

        Returns:
            处理后的题目列表
        """
        logger.info(f"开始批量处理 {len(raw_data_list)} 条题目数据")

        processed_questions = []

        for i, raw_data in enumerate(raw_data_list):
            if i % 100 == 0:
                logger.info(f"已处理 {i}/{len(raw_data_list)} 条数据")

            processed_question = self.process_raw_question(raw_data)
            if processed_question:
                processed_questions.append(processed_question)

        logger.info(f"批量处理完成: 成功 {len(processed_questions)} 条, 失败 {self.stats['failed_processed']} 条")

        return processed_questions

    def process_file(self, input_file: Path, output_file: Path) -> None:
        """
        处理文件

        Args:
            input_file: 输入文件路径
            output_file: 输出文件路径
        """
        import json

        logger.info(f"开始处理文件: {input_file}")

        try:
            # 读取原始数据
            with open(input_file, 'r', encoding='utf-8') as f:
                if input_file.suffix == '.jsonl':
                    # JSONL格式
                    raw_data_list = [json.loads(line) for line in f]
                else:
                    # JSON格式
                    raw_data_list = json.load(f)

            # 处理数据
            processed_questions = self.process_batch(raw_data_list)

            # 保存结果
            output_data = [question.to_dict() for question in processed_questions]

            output_file.parent.mkdir(parents=True, exist_ok=True)
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(output_data, f, ensure_ascii=False, indent=2)

            logger.info(f"处理完成，结果已保存到: {output_file}")

        except Exception as e:
            logger.error(f"处理文件失败: {str(e)}")
            raise

    def get_processing_statistics(self) -> Dict[str, Any]:
        """获取处理统计信息"""
        stats = self.stats.copy()

        if stats['total_processed'] > 0:
            stats['success_rate'] = stats['successful_processed'] / stats['total_processed']
            stats['failure_rate'] = stats['failed_processed'] / stats['total_processed']
        else:
            stats['success_rate'] = 0.0
            stats['failure_rate'] = 0.0

        return stats

    def reset_statistics(self) -> None:
        """重置统计信息"""
        self.stats = {
            'total_processed': 0,
            'successful_processed': 0,
            'failed_processed': 0,
            'processing_errors': []
        }

    def validate_configuration(self) -> List[str]:
        """
        验证配置有效性

        Returns:
            错误信息列表
        """
        errors = []

        # 检查文本处理配置
        if self.config.enable_text_processing:
            if not self.text_processor:
                errors.append("文本处理已启用但文本处理器未初始化")

        # 检查公式处理配置
        if self.config.enable_formula_processing:
            if not self.formula_processor:
                errors.append("公式处理已启用但公式处理器未初始化")

        return errors

    def create_sample_data(self, sample_size: int = 10) -> List[Dict[str, Any]]:
        """
        创建样本数据用于测试

        Args:
            sample_size: 样本数量

        Returns:
            样本数据列表
        """
        samples = []

        for i in range(sample_size):
            sample = {
                "id": f"sample_{i+1:03d}",
                "question_info": {
                    "raw_content": {
                        "title": f"这是第{i+1}道数学题目",
                        "option_a": "选项A",
                        "option_b": "选项B",
                        "option_c": "选项C",
                        "option_d": "选项D"
                    }
                },
                "answer_info": {
                    "raw_content": {
                        "answer1": "A" if i % 2 == 0 else "B"
                    }
                },
                "type": "选择题" if i % 3 == 0 else "解答题",
                "difficulty": "容易" if i % 4 == 0 else "一般",
                "course": "数学",
                "grade": "七年级"
            }
            samples.append(sample)

        return samples

    def __call__(self, raw_data: Dict[str, Any]) -> Optional[BaseProcessedQuestion]:
        """
        使处理器可调用

        Args:
            raw_data: 原始题目数据

        Returns:
            处理后的题目对象
        """
        return self.process_raw_question(raw_data)