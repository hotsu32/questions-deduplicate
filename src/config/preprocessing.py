"""
数据预处理配置管理

定义数据预处理过程中的各种配置选项和参数设置。
"""

from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional
from pathlib import Path
import yaml
import os


@dataclass
class TextProcessingConfig:
    """文本处理配置"""

    # HTML处理配置
    remove_html_tags: bool = True
    keep_html_structure: bool = False
    allowed_html_tags: List[str] = field(default_factory=lambda: ['div', 'p', 'span', 'strong', 'em', 'br'])

    # 文本清洗配置
    remove_whitespace: bool = True
    normalize_whitespace: bool = True
    remove_special_chars: bool = False
    preserve_math_content: bool = True

    # 分词配置
    tokenize: bool = True
    min_token_length: int = 2
    max_token_length: int = 50
    stop_words: List[str] = field(default_factory=lambda: [
        '的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一', '一个', '上', '也', '很',
        '到', '说', '要', '去', '你', '会', '着', '没有', '看', '好', '自己', '这'
    ])

    # 内容长度限制
    min_content_length: int = 5
    max_content_length: int = 2000
    max_answer_length: int = 500


@dataclass
class FormulaProcessingConfig:
    """LaTeX公式处理配置"""

    enable_formula_extraction: bool = True
    enable_sympy_parsing: bool = True
    enable_formula_normalization: bool = True
    preserve_formula_format: bool = True
    normalize_formulas: bool = True

    # 公式识别模式
    latex_delimiters: List[str] = field(default_factory=lambda: [
        r'\$([^$]+)\$',  # 行内公式 $...$
        r'\\\((.*?)\\\)',  # 行内公式 \(...\)
        r'\\\\begin\\{(equation|align|gather|multline)\\}(.*?)\\\\end\\{\\1\\}',  # 环境公式
        r'\\\[(.*?)\\\]',  # 显示公式 \[...\]
        r'\$\$([^$]+)\$\$',  # 行间公式 $$...$$
    ])

    # 公式标准化配置
    replace_special_commands: bool = True
    normalize_symbols: bool = True
    extract_variables: bool = True

    # 相似度比较权重
    enable_text_comparison: bool = True
    text_similarity_weight: float = 0.4
    enable_structure_comparison: bool = True
    structure_similarity_weight: float = 0.4
    enable_variable_comparison: bool = True
    variable_similarity_weight: float = 0.2

    # 处理选项
    remove_formulas_from_text: bool = False
    max_formula_count: int = 10


@dataclass
class ImageProcessingConfig:
    """图片处理配置"""

    enable_image_extraction: bool = True
    extract_image_paths: bool = True
    normalize_image_paths: bool = True

    # 图片路径处理
    base_path: str = "/tikuimages"
    path_patterns: List[str] = field(default_factory=lambda: [
        r'img[^>]*src=["\']([^"\']+)["\']',  # <img src="...">
        r'\[img\]\(([^\)]+)\)',                 # [img](...)
        r'\\includegraphics\{([^}]+)\}',           # \includegraphics{...}
    ])

    # 图片信息收集
    extract_image_info: bool = True
    image_extensions: List[str] = field(default_factory=lambda: [
        '.png', '.jpg', '.jpeg', '.gif', '.bmp', '.svg'
    ])


@dataclass
class ValidationConfig:
    """数据验证配置"""

    # 验证开关
    enable_required_fields: bool = True
    enable_content_length: bool = True
    enable_text_quality: bool = True
    enable_answer_format: bool = True
    enable_metadata_consistency: bool = True
    enable_formula_validity: bool = True
    enable_question_type_consistency: bool = True
    enable_duplicate_content: bool = True
    enable_special_characters: bool = True
    enable_language_balance: bool = True

    # 阈值设置
    min_content_length: int = 5
    max_content_length: int = 2000
    max_answer_length: int = 500
    max_formula_count: int = 10
    duplicate_threshold: float = 0.9

    # 必需字段
    required_fields: List[str] = field(default_factory=lambda: [
        'id', 'content', 'content_type'
    ])

    # 字段长度限制
    max_id_length: int = 100
    max_type_length: int = 50
    max_grade_length: int = 20

    # 内容验证
    validate_content_not_empty: bool = True
    validate_chinese_content: bool = True
    min_chinese_ratio: float = 0.1  # 中文字符最小比例

    # 数据质量检查
    check_duplicate_ids: bool = True
    check_invalid_characters: bool = True
    max_processing_errors: int = 10


@dataclass
class PreprocessingConfig:
    """数据预处理总配置"""

    # === 基础配置 ===
    enable_text_processing: bool = True
    enable_formula_processing: bool = True
    enable_image_processing: bool = True
    enable_data_validation: bool = True

    # === 子模块配置 ===
    text_config: TextProcessingConfig = field(default_factory=TextProcessingConfig)
    formula_config: FormulaProcessingConfig = field(default_factory=FormulaProcessingConfig)
    image_config: ImageProcessingConfig = field(default_factory=ImageProcessingConfig)
    validation_config: ValidationConfig = field(default_factory=ValidationConfig)

    # === 处理配置 ===
    processing_mode: str = "complete"  # complete, text_only, minimal
    parallel_processing: bool = True
    batch_size: int = 1000
    max_workers: int = 4

    # === 输出配置 ===
    output_format: str = "json"
    output_encoding: str = "utf-8"
    include_metadata: bool = True

    # === 文本处理配置 ===
    include_solutions_in_text: bool = True
    include_formulas_in_text: bool = True

    # === 日志和调试 ===
    enable_logging: bool = True
    log_level: str = "INFO"
    save_processing_stats: bool = True
    verbose_output: bool = False

    # === 性能配置 ===
    memory_limit_mb: int = 1024
    timeout_seconds: int = 300
    retry_attempts: int = 3

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'PreprocessingConfig':
        """从字典创建配置对象"""
        # 提取子配置
        text_config = TextProcessingConfig(**config_dict.get('text_config', {}))
        formula_config = FormulaProcessingConfig(**config_dict.get('formula_config', {}))
        image_config = ImageProcessingConfig(**config_dict.get('image_config', {}))
        validation_config = ValidationConfig(**config_dict.get('validation_config', {}))

        # 提取主配置参数，排除子配置
        main_config_keys = [
            'enable_text_processing', 'enable_formula_processing',
            'enable_image_processing', 'enable_data_validation'
        ]

        kwargs = {}
        for key in main_config_keys:
            if key in config_dict:
                kwargs[key] = config_dict[key]
            else:
                # 使用默认值
                if key == 'enable_text_processing':
                    kwargs[key] = True
                elif key == 'enable_formula_processing':
                    kwargs[key] = True
                elif key == 'enable_image_processing':
                    kwargs[key] = True
                elif key == 'enable_data_validation':
                    kwargs[key] = True

        return cls(
            text_config=text_config,
            formula_config=formula_config,
            image_config=image_config,
            validation_config=validation_config,
            **kwargs
        )

    @classmethod
    def from_file(cls, config_path: str) -> 'PreprocessingConfig':
        """从文件加载配置"""
        config_path = Path(config_path)

        if not config_path.exists():
            raise FileNotFoundError(f"配置文件不存在: {config_path}")

        if config_path.suffix.lower() == '.yaml' or config_path.suffix.lower() == '.yml':
            with open(config_path, 'r', encoding='utf-8') as f:
                config_dict = yaml.safe_load(f)
        else:
            raise ValueError(f"不支持的配置文件格式: {config_path.suffix}")

        # 处理preprocessing键
        if isinstance(config_dict, dict) and 'preprocessing' in config_dict:
            config_dict = config_dict['preprocessing']

        return cls.from_dict(config_dict)

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            'enable_text_processing': self.enable_text_processing,
            'enable_formula_processing': self.enable_formula_processing,
            'enable_image_processing': self.enable_image_processing,
            'enable_data_validation': self.enable_data_validation,
            'text_config': {
                'remove_html_tags': self.text_config.remove_html_tags,
                'keep_html_structure': self.text_config.keep_html_structure,
                'allowed_html_tags': self.text_config.allowed_html_tags,
                'remove_whitespace': self.text_config.remove_whitespace,
                'normalize_whitespace': self.text_config.normalize_whitespace,
                'remove_special_chars': self.text_config.remove_special_chars,
                'preserve_math_content': self.text_config.preserve_math_content,
                'tokenize': self.text_config.tokenize,
                'min_token_length': self.text_config.min_token_length,
                'max_token_length': self.text_config.max_token_length,
                'stop_words': self.text_config.stop_words,
                'min_content_length': self.text_config.min_content_length,
                'max_content_length': self.text_config.max_content_length,
                'max_answer_length': self.text_config.max_answer_length,
            },
            'formula_config': {
                'enable_formula_extraction': self.formula_config.enable_formula_extraction,
                'preserve_formula_format': self.formula_config.preserve_formula_format,
                'normalize_formulas': self.formula_config.normalize_formulas,
                'latex_delimiters': self.formula_config.latex_delimiters,
                'replace_special_commands': self.formula_config.replace_special_commands,
                'normalize_symbols': self.formula_config.normalize_symbols,
                'extract_variables': self.formula_config.extract_variables,
            },
            'image_config': {
                'enable_image_extraction': self.image_config.enable_image_extraction,
                'extract_image_paths': self.image_config.extract_image_paths,
                'normalize_image_paths': self.image_config.normalize_image_paths,
                'base_path': self.image_config.base_path,
                'path_patterns': self.image_config.path_patterns,
                'extract_image_info': self.image_config.extract_image_info,
                'image_extensions': self.image_config.image_extensions,
            },
            'validation_config': {
                'required_fields': self.validation_config.required_fields,
                'max_id_length': self.validation_config.max_id_length,
                'max_type_length': self.validation_config.max_type_length,
                'max_grade_length': self.validation_config.max_grade_length,
                'validate_content_not_empty': self.validation_config.validate_content_not_empty,
                'validate_chinese_content': self.validation_config.validate_chinese_content,
                'min_chinese_ratio': self.validation_config.min_chinese_ratio,
                'check_duplicate_ids': self.validation_config.check_duplicate_ids,
                'check_invalid_characters': self.validation_config.check_invalid_characters,
                'max_processing_errors': self.validation_config.max_processing_errors,
            },
            'processing_mode': self.processing_mode,
            'parallel_processing': self.parallel_processing,
            'batch_size': self.batch_size,
            'max_workers': self.max_workers,
            'output_format': self.output_format,
            'output_encoding': self.output_encoding,
            'include_metadata': self.include_metadata,
            'enable_logging': self.enable_logging,
            'log_level': self.log_level,
            'save_processing_stats': self.save_processing_stats,
            'verbose_output': self.verbose_output,
            'memory_limit_mb': self.memory_limit_mb,
            'timeout_seconds': self.timeout_seconds,
            'retry_attempts': self.retry_attempts,
        }

    def save_to_file(self, config_path: str) -> None:
        """保存配置到文件"""
        config_path = Path(config_path)
        config_dict = {
            'preprocessing': self.to_dict()
        }

        # 确保目录存在
        config_path.parent.mkdir(parents=True, exist_ok=True)

        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(config_dict, f, default_flow_style=False, allow_unicode=True, indent=2)

    def get_mode(self) -> str:
        """获取处理模式描述"""
        mode_descriptions = {
            'complete': '完整处理：文本+公式+图片',
            'text_only': '仅文本处理',
            'minimal': '最小化处理'
        }
        return mode_descriptions.get(self.processing_mode, self.processing_mode)

    def is_feature_enabled(self, feature: str) -> bool:
        """检查功能是否启用"""
        feature_map = {
            'text': self.enable_text_processing,
            'formula': self.enable_formula_processing,
            'image': self.enable_image_processing,
            'validation': self.enable_data_validation,
        }
        return feature_map.get(feature, False)


# 默认配置实例
DEFAULT_CONFIG = PreprocessingConfig()


def get_config(config_path: Optional[str] = None) -> PreprocessingConfig:
    """获取预处理配置"""

    if config_path is None:
        # 尝试从默认位置加载配置
        default_paths = [
            "config/preprocessing_config.yaml",
            "config/preprocessing.yml",
            "preprocessing_config.yaml",
            "preprocessing_config.yml"
        ]

        for path in default_paths:
            if os.path.exists(path):
                return PreprocessingConfig.from_file(path)

        # 使用默认配置
        return DEFAULT_CONFIG
    else:
        return PreprocessingConfig.from_file(config_path)


def save_default_config(config_path: str) -> None:
    """保存默认配置到文件"""
    DEFAULT_CONFIG.save_to_file(config_path)


def load_config(config_path: str) -> PreprocessingConfig:
    """加载配置文件"""
    try:
        return PreprocessingConfig.from_file(config_path)
    except (FileNotFoundError, yaml.YAMLError, ValueError):
        # 如果文件不存在或YAML格式错误，返回默认配置
        return DEFAULT_CONFIG


def save_config(config: PreprocessingConfig, config_path: str) -> None:
    """保存配置到文件"""
    config.save_to_file(config_path)