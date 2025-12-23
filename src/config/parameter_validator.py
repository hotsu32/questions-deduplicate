"""
BM25参数验证器

提供BM25算法参数的验证功能，确保所有参数符合算法要求，
特别是防止delta=0.0等破坏性能的配置出现。

作者: Claude Code Assistant
日期: 2025-11-21
版本: 1.0
"""

from typing import Dict, Any, List, Tuple
import logging

# 设置日志
logger = logging.getLogger(__name__)

class BM25ParameterValidator:
    """BM25参数验证器"""

    def __init__(self):
        """初始化验证规则"""
        self.validation_rules = {
            'bm25l': {
                'k1': {'min': 0.1, 'max': 5.0, 'default': 1.5, 'type': float},
                'b': {'min': 0.0, 'max': 2.0, 'default': 0.75, 'type': float},
                'delta': {'min': 0.1, 'max': 2.0, 'default': 0.5, 'type': float, 'critical': True}  # 关键参数
            },
            'bm25plus': {
                'k1': {'min': 0.1, 'max': 5.0, 'default': 1.5, 'type': float},
                'b': {'min': 0.0, 'max': 2.0, 'default': 0.75, 'type': float},
                'delta': {'min': 0.1, 'max': 3.0, 'default': 1.0, 'type': float, 'critical': True}  # 关键参数
            },
            'okapi': {
                'k1': {'min': 0.1, 'max': 5.0, 'default': 1.5, 'type': float},
                'b': {'min': 0.0, 'max': 2.0, 'default': 0.75, 'type': float},
                'epsilon': {'min': 0.01, 'max': 1.0, 'default': 0.25, 'type': float}
            }
        }

    def validate_algorithm_parameters(self, algorithm: str, parameters: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """
        验证算法参数

        Args:
            algorithm: 算法名称 ('bm25l', 'bm25plus', 'okapi')
            parameters: 参数字典

        Returns:
            (是否有效, 错误消息列表)
        """
        if algorithm not in self.validation_rules:
            return False, [f"未知算法: {algorithm}"]

        rules = self.validation_rules[algorithm]
        errors = []

        for param_name, param_value in parameters.items():
            if param_name not in rules:
                errors.append(f"未知参数: {param_name}")
                continue

            rule = rules[param_name]

            # 类型检查
            if not isinstance(param_value, rule['type']):
                errors.append(f"参数 {param_name} 类型错误: 期望 {rule['type'].__name__}, 实际 {type(param_value).__name__}")
                continue

            # 范围检查
            if param_value < rule['min'] or param_value > rule['max']:
                errors.append(f"参数 {param_name} 超出范围: {param_value}, 应在 [{rule['min']}, {rule['max']}] 内")

            # 关键参数特殊检查
            if rule.get('critical', False) and param_value <= 0.0:
                errors.append(f"关键参数 {param_name} 不能为零或负数: {param_value}")

        return len(errors) == 0, errors

    def get_parameter_defaults(self, algorithm: str) -> Dict[str, Any]:
        """获取算法默认参数"""
        if algorithm not in self.validation_rules:
            raise ValueError(f"未知算法: {algorithm}")

        rules = self.validation_rules[algorithm]
        return {param: rule['default'] for param, rule in rules.items()}

    def validate_parameter_space(self, algorithm: str, parameter_space: Dict[str, List]) -> Tuple[bool, List[str]]:
        """
        验证参数空间定义

        Args:
            algorithm: 算法名称
            parameter_space: 参数空间定义

        Returns:
            (是否有效, 错误消息列表)
        """
        is_valid, errors = self.validate_algorithm_parameters(algorithm, {})

        for param_name, param_values in parameter_space.items():
            if param_name not in self.validation_rules[algorithm]:
                errors.append(f"未知参数: {param_name}")
                continue

            rule = self.validation_rules[algorithm][param_name]

            for value in param_values:
                if not isinstance(value, rule['type']):
                    errors.append(f"参数空间 {param_name} 中的值类型错误: {value}")
                    continue

                if value < rule['min'] or value > rule['max']:
                    errors.append(f"参数空间 {param_name} 中的值超出范围: {value}")

                # 关键参数检查
                if rule.get('critical', False) and value <= 0.0:
                    errors.append(f"参数空间 {param_name} 包含无效值: {value}")

        return len(errors) == 0, errors

    def apply_parameter_defaults(self, algorithm: str, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """应用默认参数到给定参数字典"""
        defaults = self.get_parameter_defaults(algorithm)
        result = defaults.copy()
        result.update(parameters)
        return result

    def log_parameter_validation(self, algorithm: str, parameters: Dict[str, Any], context: str = ""):
        """记录参数验证日志"""
        is_valid, errors = self.validate_algorithm_parameters(algorithm, parameters)

        if is_valid:
            logger.info(f"✅ {context} {algorithm} 参数验证通过: {parameters}")
        else:
            logger.error(f"❌ {context} {algorithm} 参数验证失败: {parameters}")
            for error in errors:
                logger.error(f"   - {error}")

    def check_critical_parameter_issues(self, algorithm: str, parameters: Dict[str, Any]) -> List[str]:
        """专门检查关键参数问题"""
        issues = []

        if algorithm in ['bm25l', 'bm25plus'] and 'delta' in parameters:
            if parameters['delta'] <= 0.0:
                issues.append(f"🚨 关键问题: {algorithm} delta参数为零或负数 ({parameters['delta']}) - 这会导致严重的性能下降!")
                issues.append(f"   推荐范围: [0.1, 2.0], 官方默认: {self.validation_rules[algorithm]['delta']['default']}")

        return issues


# 全局验证器实例
validator = BM25ParameterValidator()

# 便捷函数
def validate_bm25_parameters(algorithm: str, parameters: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """便捷的BM25参数验证函数"""
    return validator.validate_algorithm_parameters(algorithm, parameters)

def get_safe_parameter_defaults(algorithm: str) -> Dict[str, Any]:
    """获取安全的默认参数"""
    return validator.get_parameter_defaults(algorithm)

def check_parameter_health(algorithm: str, parameters: Dict[str, Any]) -> Dict[str, Any]:
    """全面检查参数健康状态"""
    health_report = {
        'algorithm': algorithm,
        'parameters': parameters,
        'is_valid': False,
        'errors': [],
        'warnings': [],
        'critical_issues': []
    }

    # 基本验证
    is_valid, errors = validator.validate_algorithm_parameters(algorithm, parameters)
    health_report['is_valid'] = is_valid
    health_report['errors'] = errors

    # 关键参数检查
    critical_issues = validator.check_critical_parameter_issues(algorithm, parameters)
    health_report['critical_issues'] = critical_issues

    # 警告检查
    defaults = validator.get_parameter_defaults(algorithm)
    warnings = []
    for param, value in parameters.items():
        if param in defaults:
            default_value = defaults[param]
            if abs(value - default_value) / default_value > 0.5:  # 偏离默认值超过50%
                warnings.append(f"参数 {param}={value} 显著偏离默认值 {default_value}")

    health_report['warnings'] = warnings

    return health_report


if __name__ == "__main__":
    # 测试验证器
    print("🧪 测试BM25参数验证器")

    # 测试有效参数
    test_cases = [
        ('bm25l', {'k1': 1.5, 'b': 0.75, 'delta': 0.5}),
        ('bm25plus', {'k1': 1.5, 'b': 0.75, 'delta': 1.0}),
        ('okapi', {'k1': 1.5, 'b': 0.75, 'epsilon': 0.25})
    ]

    for algorithm, params in test_cases:
        health = check_parameter_health(algorithm, params)
        print(f"\n📊 {algorithm} 参数健康检查:")
        print(f"   有效性: {'✅' if health['is_valid'] else '❌'}")
        print(f"   错误: {health['errors']}")
        print(f"   警告: {health['warnings']}")
        print(f"   关键问题: {health['critical_issues']}")

    # 测试无效参数
    print("\n🚨 测试无效参数:")
    invalid_test = ('bm25l', {'k1': 1.5, 'b': 0.75, 'delta': 0.0})
    health = check_parameter_health(*invalid_test)
    print(f"   {invalid_test[0]} 参数健康检查:")
    print(f"   有效性: {'✅' if health['is_valid'] else '❌'}")
    for issue in health['critical_issues']:
        print(f"   ⚠️  {issue}")