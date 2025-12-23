#!/usr/bin/env python3
"""
BM25终极测试配置管理器
负责生成所有测试配置的矩阵和参数组合
"""

from typing import List, Dict, Any
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from engines.ultimate_bm25_engine import (
    FieldConfiguration,
    AlgorithmConfiguration,
    TestConfiguration
)
from config.parameter_validator import BM25ParameterValidator

class UltimateTestConfigurationManager:
    """终极测试配置管理器"""

    def __init__(self):
        self.field_configurations = self._load_field_configurations()
        self.algorithm_configurations = self._load_algorithm_configurations()
        self.parameter_validator = BM25ParameterValidator()
        self._validate_algorithm_configurations()

    def _load_field_configurations(self) -> Dict[str, FieldConfiguration]:
        """加载字段配置"""
        return {
            'content_only': FieldConfiguration(
                name='content_only',
                fields=['content'],
                weights={'content': 1.0}
            ),
            'content_answer': FieldConfiguration(
                name='content_answer',
                fields=['content', 'answer'],
                weights={'content': 1.0, 'answer': 1.0}  # 等权
            ),
            'full_text': FieldConfiguration(
                name='full_text',
                fields=['full_text'],
                weights={'full_text': 1.0}
            )
        }

    def _load_algorithm_configurations(self) -> Dict[str, AlgorithmConfiguration]:
        """加载算法配置（优化版本）"""
        return {
            'okapi': AlgorithmConfiguration(
                name='okapi',
                parameters=['k1', 'b'],
                parameter_space={
                    'k1': [0.8, 1.2, 1.5, 1.8, 2.0],           # 5个值，精简
                    'b': [0.3, 0.5, 0.75, 0.85, 1.0]          # 5个值，精简
                }
            ),
            'bm25l': AlgorithmConfiguration(
                name='bm25l',
                parameters=['k1', 'b', 'delta'],
                parameter_space={
                    'k1': [0.8, 1.2, 1.5, 1.8, 2.0],          # 5个值
                    'b': [0.3, 0.5, 0.75, 0.85, 1.0],         # 5个值
                    'delta': [0.25, 0.5, 0.75, 1.0]           # 4个值 - 移除delta=0.0，BM25L官方默认0.5
                }
            ),
            'bm25plus': AlgorithmConfiguration(
                name='bm25plus',
                parameters=['k1', 'b', 'delta'],
                parameter_space={
                    'k1': [0.8, 1.2, 1.5, 1.8, 2.0],          # 5个值
                    'b': [0.3, 0.5, 0.75, 0.85, 1.0],         # 5个值
                    'delta': [0.5, 1.0, 1.5, 2.0]             # 4个值 - 移除delta=0.0，BM25Plus官方默认1.0
                }
            )
        }

    def _validate_algorithm_configurations(self):
        """验证算法配置的参数空间"""
        print("🔍 验证算法配置参数空间...")

        for alg_name, alg_config in self.algorithm_configurations.items():
            is_valid, errors = self.parameter_validator.validate_parameter_space(
                alg_name, alg_config.parameter_space
            )

            if is_valid:
                print(f"   ✅ {alg_name}: 参数空间验证通过")
            else:
                print(f"   ❌ {alg_name}: 参数空间验证失败")
                for error in errors:
                    print(f"      错误: {error}")
                raise ValueError(f"算法配置 {alg_name} 验证失败: {errors[0]}")

        print("✅ 所有算法配置验证完成")

    def generate_test_matrix(self) -> List[TestConfiguration]:
        """生成完整的测试矩阵

        Returns:
            所有测试配置的列表
        """
        print("🔧 生成测试配置矩阵...")

        all_configurations = []
        config_counter = 0

        for field_name, field_config in self.field_configurations.items():
            print(f"\n📁 字段配置: {field_name}")

            for alg_name, alg_config in self.algorithm_configurations.items():
                print(f"   🧮 算法: {alg_name}")

                # 生成参数组合
                parameter_combinations = self._generate_parameter_combinations(alg_config)
                print(f"   📊 参数组合数: {len(parameter_combinations)}")

                for param_combo in parameter_combinations:
                    config_counter += 1
                    config_id = f"{field_name}_{alg_name}_{config_counter:04d}"

                    test_config = TestConfiguration(
                        id=config_id,
                        field_config=field_config,
                        algorithm_config=alg_config,
                        parameter_combination=param_combo
                    )

                    all_configurations.append(test_config)

        print(f"\n✅ 测试矩阵生成完成")
        print(f"   总配置数: {len(all_configurations)}")
        print(f"   字段配置: {len(self.field_configurations)} 种")
        print(f"   算法变体: {len(self.algorithm_configurations)} 种")

        # 打印详细统计
        self._print_configuration_statistics(all_configurations)

        return all_configurations

    def _generate_parameter_combinations(self, alg_config: AlgorithmConfiguration) -> List[Dict[str, float]]:
        """生成参数组合

        Args:
            alg_config: 算法配置

        Returns:
            参数组合列表
        """
        param_space = alg_config.parameter_space
        param_names = alg_config.parameters

        # 使用网格搜索生成所有组合
        combinations = self._cartesian_product(param_names, param_space)

        return combinations

    def _cartesian_product(self, param_names: List[str], param_space: Dict[str, List[float]]) -> List[Dict[str, float]]:
        """计算参数的笛卡尔积"""
        import itertools

        # 获取每个参数的值列表
        param_values = [param_space[name] for name in param_names]

        # 计算笛卡尔积
        product = list(itertools.product(*param_values))

        # 转换为字典列表
        combinations = []
        for values in product:
            combo = {}
            for i, param_name in enumerate(param_names):
                combo[param_name] = values[i]
            combinations.append(combo)

        return combinations

    def _print_configuration_statistics(self, configurations: List[TestConfiguration]) -> None:
        """打印配置统计信息"""
        print(f"\n📈 配置详细统计:")

        # 按字段配置统计
        field_stats = {}
        for config in configurations:
            field_name = config.field_config.name
            if field_name not in field_stats:
                field_stats[field_name] = 0
            field_stats[field_name] += 1

        print(f"   按字段配置分布:")
        for field_name, count in field_stats.items():
            print(f"     {field_name}: {count} 个配置")

        # 按算法统计
        alg_stats = {}
        for config in configurations:
            alg_name = config.algorithm_config.name
            if alg_name not in alg_stats:
                alg_stats[alg_name] = 0
            alg_stats[alg_name] += 1

        print(f"   按算法变体分布:")
        for alg_name, count in alg_stats.items():
            print(f"     {alg_name}: {count} 个配置")

        # 详细组合统计
        print(f"   详细组合统计:")
        for field_name in field_stats.keys():
            print(f"     {field_name}:")
            for alg_name in alg_stats.keys():
                count = len([c for c in configurations
                           if c.field_config.name == field_name and c.algorithm_config.name == alg_name])
                print(f"       - {alg_name}: {count} 个配置")

    def get_field_configurations(self) -> Dict[str, FieldConfiguration]:
        """获取字段配置"""
        return self.field_configurations

    def get_algorithm_configurations(self) -> Dict[str, AlgorithmConfiguration]:
        """获取算法配置"""
        return self.algorithm_configurations

    def get_configuration_by_id(self, config_id: str, configurations: List[TestConfiguration]) -> TestConfiguration:
        """根据ID获取配置"""
        for config in configurations:
            if config.id == config_id:
                return config
        raise ValueError(f"未找到配置ID: {config_id}")

    def save_configurations_to_file(self, configurations: List[TestConfiguration],
                                   output_file: str) -> None:
        """保存配置到文件"""
        import json

        # 转换为可序列化格式
        serializable_configs = []
        for config in configurations:
            serializable_configs.append({
                'id': config.id,
                'field_config': {
                    'name': config.field_config.name,
                    'fields': config.field_config.fields,
                    'weights': config.field_config.weights
                },
                'algorithm_config': {
                    'name': config.algorithm_config.name,
                    'parameters': config.algorithm_config.parameters
                },
                'parameter_combination': config.parameter_combination
            })

        data = {
            'total_configurations': len(configurations),
            'field_configurations': len(self.field_configurations),
            'algorithm_configurations': len(self.algorithm_configurations),
            'configurations': serializable_configs
        }

        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        print(f"💾 配置已保存到: {output_file}")

    def load_configurations_from_file(self, input_file: str) -> List[TestConfiguration]:
        """从文件加载配置"""
        import json

        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)

        configurations = []
        for config_data in data['configurations']:
            field_config = FieldConfiguration(
                name=config_data['field_config']['name'],
                fields=config_data['field_config']['fields'],
                weights=config_data['field_config']['weights']
            )

            algorithm_config = AlgorithmConfiguration(
                name=config_data['algorithm_config']['name'],
                parameters=config_data['algorithm_config']['parameters'],
                parameter_space={}  # 从文件加载时不需要参数空间
            )

            test_config = TestConfiguration(
                id=config_data['id'],
                field_config=field_config,
                algorithm_config=algorithm_config,
                parameter_combination=config_data['parameter_combination']
            )

            configurations.append(test_config)

        print(f"📂 从文件加载了 {len(configurations)} 个配置")
        return configurations


def main():
    """主函数 - 测试配置管理器"""
    print("🚀 测试BM25终极配置管理器")

    # 创建配置管理器
    manager = UltimateTestConfigurationManager()

    # 生成测试矩阵
    configurations = manager.generate_test_matrix()

    # 保存配置
    output_dir = "evaluation/configs"
    import os
    os.makedirs(output_dir, exist_ok=True)

    config_file = f"{output_dir}/ultimate_test_configurations.json"
    manager.save_configurations_to_file(configurations, config_file)

    print(f"\n🎉 配置管理器测试完成！")
    print(f"   生成了 {len(configurations)} 个测试配置")
    print(f"   配置文件: {config_file}")

if __name__ == "__main__":
    main()