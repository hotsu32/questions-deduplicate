#!/usr/bin/env python3
"""
层次化结果分析器
提供按字段配置→算法变体→参数组合的层次化分析
"""

import json
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
from ..engines.ultimate_bm25_engine import TestResult

class HierarchicalResultAnalyzer:
    """层次化结果分析器"""

    def __init__(self):
        self.results = []
        self.analysis_cache = {}
        self.field_configurations = ['content_only', 'content_answer', 'full_text']
        self.algorithm_configurations = ['okapi', 'bm25l', 'bm25plus']

    def load_results(self, results: List[TestResult]) -> None:
        """加载测试结果"""
        self.results = results
        self.analysis_cache = {}
        print(f"📊 加载了 {len(results)} 个测试结果")

    def analyze_by_field_configuration(self) -> Dict[str, Dict[str, Any]]:
        """按字段配置进行层次化分析

        Returns:
            按字段配置分组的分析结果
        """
        cache_key = 'field_analysis'
        if cache_key in self.analysis_cache:
            return self.analysis_cache[cache_key]

        print("🔍 按字段配置分析结果...")

        field_analysis = {}

        for field_config in self.field_configurations:
            print(f"   分析字段配置: {field_config}")

            # 筛选该字段配置下的所有结果
            field_results = [r for r in self.results
                           if r.field_config_name == field_config]

            if not field_results:
                print(f"     警告: 字段配置 {field_config} 没有测试结果")
                continue

            # 按算法变体进一步分析
            algorithm_results = self._group_by_algorithm(field_results)

            # 找出每种算法的最优配置
            best_by_algorithm = {}
            for alg_name, alg_results in algorithm_results.items():
                if alg_results:
                    best_result = max(alg_results, key=lambda x: x.hit_at_1)
                    best_by_algorithm[alg_name] = {
                        'best_result': best_result,
                        'all_results': alg_results,
                        'statistics': self._calculate_algorithm_statistics(alg_results)
                    }

            # 在该字段配置下找出全局最佳配置
            global_best = max(field_results, key=lambda x: x.hit_at_1)

            # 构建字段配置分析结果
            field_analysis[field_config] = {
                'field_config': field_config,
                'total_configurations': len(field_results),
                'algorithm_results': algorithm_results,
                'best_by_algorithm': best_by_algorithm,
                'global_best': global_best,
                'statistics': self._calculate_field_statistics(field_results),
                'parameter_analysis': self._analyze_parameters_by_field(field_results)
            }

        self.analysis_cache[cache_key] = field_analysis
        return field_analysis

    def analyze_by_algorithm_variant(self) -> Dict[str, Dict[str, Any]]:
        """按算法变体进行层次化分析

        Returns:
            按算法变体分组的分析结果
        """
        cache_key = 'algorithm_analysis'
        if cache_key in self.analysis_cache:
            return self.analysis_cache[cache_key]

        print("🧮 按算法变体分析结果...")

        algorithm_analysis = {}

        for alg_name in self.algorithm_configurations:
            print(f"   分析算法变体: {alg_name}")

            # 筛选该算法变体下的所有结果
            alg_results = [r for r in self.results
                          if r.algorithm_name == alg_name]

            if not alg_results:
                print(f"     警告: 算法变体 {alg_name} 没有测试结果")
                continue

            # 按字段配置进一步分析
            field_results = self._group_by_field(alg_results)

            # 找出每种字段配置的最优配置
            best_by_field = {}
            for field_name, field_alg_results in field_results.items():
                if field_alg_results:
                    best_result = max(field_alg_results, key=lambda x: x.hit_at_1)
                    best_by_field[field_name] = {
                        'best_result': best_result,
                        'all_results': field_alg_results,
                        'statistics': self._calculate_field_alg_statistics(field_alg_results)
                    }

            # 在该算法变体下找出全局最佳配置
            global_best = max(alg_results, key=lambda x: x.hit_at_1)

            # 构建算法变体分析结果
            algorithm_analysis[alg_name] = {
                'algorithm': alg_name,
                'total_configurations': len(alg_results),
                'field_results': field_results,
                'best_by_field': best_by_field,
                'global_best': global_best,
                'statistics': self._calculate_algorithm_overall_statistics(alg_results),
                'parameter_analysis': self._analyze_parameters_by_algorithm(alg_results)
            }

        self.analysis_cache[cache_key] = algorithm_analysis
        return algorithm_analysis

    def find_optimal_configurations(self) -> List[Dict[str, Any]]:
        """找出最优配置推荐

        Returns:
            每种字段配置下的最优配置推荐
        """
        print("🏆 寻找最优配置推荐...")

        field_analysis = self.analyze_by_field_configuration()
        optimal_configs = []

        for field_name, field_data in field_analysis.items():
            print(f"   分析字段配置: {field_name}")

            # 在该字段配置下找出全局最佳配置
            best_config = field_data['global_best']

            # 分析不同算法的排名
            algorithm_rankings = []
            for alg_name, alg_data in field_data['best_by_algorithm'].items():
                algorithm_rankings.append({
                    'algorithm': alg_name,
                    'hit_at_1': alg_data['best_result'].hit_at_1,
                    'mrr': alg_data['best_result'].mrr,
                    'response_time': alg_data['best_result'].avg_response_time,
                    'parameters': alg_data['best_result'].parameters
                })

            # 按Hit@1排序
            algorithm_rankings.sort(key=lambda x: x['hit_at_1'], reverse=True)

            optimal_config = {
                'field_configuration': field_name,
                'recommended_algorithm': best_config.algorithm_name,
                'recommended_parameters': best_config.parameters,
                'expected_performance': {
                    'hit_at_1': best_config.hit_at_1,
                    'hit_at_3': best_config.hit_at_3,
                    'hit_at_5': best_config.hit_at_5,
                    'hit_at_10': best_config.hit_at_10,
                    'mrr': best_config.mrr,
                    'response_time': best_config.avg_response_time
                },
                'algorithm_rankings': algorithm_rankings,
                'confidence_level': self._calculate_confidence_level(
                    field_data['best_by_algorithm'][best_config.algorithm_name]['all_results']
                ),
                'total_tested': field_data['total_configurations']
            }

            optimal_configs.append(optimal_config)

        return optimal_configs

    def _group_by_algorithm(self, field_results: List[TestResult]) -> Dict[str, List[TestResult]]:
        """按算法分组结果"""
        algorithm_results = {}
        for result in field_results:
            alg_name = result.algorithm_name
            if alg_name not in algorithm_results:
                algorithm_results[alg_name] = []
            algorithm_results[alg_name].append(result)
        return algorithm_results

    def _group_by_field(self, alg_results: List[TestResult]) -> Dict[str, List[TestResult]]:
        """按字段配置分组结果"""
        field_results = {}
        for result in alg_results:
            field_name = result.field_config_name
            if field_name not in field_results:
                field_results[field_name] = []
            field_results[field_name].append(result)
        return field_results

    def _calculate_field_statistics(self, field_results: List[TestResult]) -> Dict[str, float]:
        """计算字段配置统计信息"""
        hit_at_1_scores = [r.hit_at_1 for r in field_results]
        mrr_scores = [r.mrr for r in field_results]
        response_times = [r.avg_response_time for r in field_results]

        return {
            'hit_at_1_mean': np.mean(hit_at_1_scores),
            'hit_at_1_std': np.std(hit_at_1_scores),
            'hit_at_1_max': np.max(hit_at_1_scores),
            'hit_at_1_min': np.min(hit_at_1_scores),
            'mrr_mean': np.mean(mrr_scores),
            'mrr_std': np.std(mrr_scores),
            'mrr_max': np.max(mrr_scores),
            'mrr_min': np.min(mrr_scores),
            'response_time_mean': np.mean(response_times),
            'response_time_std': np.std(response_times),
            'response_time_max': np.max(response_times),
            'response_time_min': np.min(response_times)
        }

    def _calculate_algorithm_statistics(self, alg_results: List[TestResult]) -> Dict[str, float]:
        """计算算法统计信息"""
        return self._calculate_field_statistics(alg_results)

    def _calculate_field_alg_statistics(self, field_alg_results: List[TestResult]) -> Dict[str, float]:
        """计算字段-算法组合统计信息"""
        return self._calculate_field_statistics(field_alg_results)

    def _calculate_algorithm_overall_statistics(self, alg_results: List[TestResult]) -> Dict[str, float]:
        """计算算法整体统计信息"""
        return self._calculate_field_statistics(alg_results)

    def _analyze_parameters_by_field(self, field_results: List[TestResult]) -> Dict[str, Any]:
        """分析字段配置下的参数影响"""
        param_analysis = {
            'k1_analysis': {},
            'b_analysis': {},
            'delta_analysis': {}      # for bm25l and bm25plus
        }

        # 按算法分别分析参数
        for alg_name in self.algorithm_configurations:
            alg_results = [r for r in field_results if r.algorithm_name == alg_name]

            if not alg_results:
                continue

            # k1参数分析
            k1_values = [r.parameters.get('k1', 0) for r in alg_results]
            hit_at_1_scores = [r.hit_at_1 for r in alg_results]

            if len(k1_values) > 1:
                correlation = np.corrcoef(k1_values, hit_at_1_scores)[0, 1]
                best_k1 = k1_values[np.argmax(hit_at_1_scores)]
            else:
                correlation = 0
                best_k1 = k1_values[0] if k1_values else 0

            param_analysis['k1_analysis'][alg_name] = {
                'correlation': correlation,
                'best_value': best_k1,
                'value_range': [min(k1_values), max(k1_values)] if k1_values else [0, 0]
            }

            # b参数分析
            b_values = [r.parameters.get('b', 0) for r in alg_results]
            if len(b_values) > 1:
                correlation = np.corrcoef(b_values, hit_at_1_scores)[0, 1]
                best_b = b_values[np.argmax(hit_at_1_scores)]
            else:
                correlation = 0
                best_b = b_values[0] if b_values else 0

            param_analysis['b_analysis'][alg_name] = {
                'correlation': correlation,
                'best_value': best_b,
                'value_range': [min(b_values), max(b_values)] if b_values else [0, 0]
            }

            # delta参数分析（bm25l和bm25plus）
            if alg_name in ['bm25l', 'bm25plus']:
                delta_values = [r.parameters.get('delta', 0) for r in alg_results]
                if len(delta_values) > 1:
                    correlation = np.corrcoef(delta_values, hit_at_1_scores)[0, 1]
                    best_delta = delta_values[np.argmax(hit_at_1_scores)]
                else:
                    correlation = 0
                    best_delta = delta_values[0] if delta_values else 0

                param_analysis['delta_analysis'][alg_name] = {
                    'correlation': correlation,
                    'best_value': best_delta,
                    'value_range': [min(delta_values), max(delta_values)] if delta_values else [0, 0]
                }

        return param_analysis

    def _analyze_parameters_by_algorithm(self, alg_results: List[TestResult]) -> Dict[str, Any]:
        """分析算法变体下的参数影响"""
        # 复用字段配置参数分析的方法
        return self._analyze_parameters_by_field(alg_results)

    def _calculate_confidence_level(self, best_results: List[TestResult]) -> str:
        """计算推荐的置信度"""
        if len(best_results) <= 1:
            return "低"

        hit_at_1_scores = [r.hit_at_1 for r in best_results]
        std_dev = np.std(hit_at_1_scores)
        mean_score = np.mean(hit_at_1_scores)

        # 基于标准差和均值的关系确定置信度
        cv = std_dev / mean_score if mean_score > 0 else float('inf')

        if cv < 0.05:
            return "高"
        elif cv < 0.15:
            return "中"
        else:
            return "低"

    def generate_comprehensive_analysis(self) -> Dict[str, Any]:
        """生成综合分析报告"""
        print("📊 生成综合层次化分析...")

        if not self.results:
            print("❌ 没有测试结果可供分析")
            return {}

        # 执行各层分析
        field_analysis = self.analyze_by_field_configuration()
        algorithm_analysis = self.analyze_by_algorithm_variant()
        optimal_configs = self.find_optimal_configurations()

        # 计算总体统计
        overall_stats = self._calculate_overall_statistics()

        # 生成参数对比分析
        parameter_comparison = self._generate_parameter_comparison()

        comprehensive_analysis = {
            'timestamp': time.time(),
            'total_results': len(self.results),
            'overall_statistics': overall_stats,
            'field_configuration_analysis': field_analysis,
            'algorithm_variant_analysis': algorithm_analysis,
            'optimal_configurations': optimal_configs,
            'parameter_comparison': parameter_comparison,
            'summary': {
                'total_field_configs': len(field_analysis),
                'total_algorithm_variants': len(algorithm_analysis),
                'best_overall_config': max(self.results, key=lambda x: x.hit_at_1),
                'average_hit_at_1': overall_stats['hit_at_1_mean'],
                'average_mrr': overall_stats['mrr_mean'],
                'average_response_time': overall_stats['response_time_mean']
            }
        }

        return comprehensive_analysis

    def _calculate_overall_statistics(self) -> Dict[str, float]:
        """计算总体统计信息"""
        hit_at_1_scores = [r.hit_at_1 for r in self.results]
        mrr_scores = [r.mrr for r in self.results]
        response_times = [r.avg_response_time for r in self.results]

        return {
            'hit_at_1_mean': np.mean(hit_at_1_scores),
            'hit_at_1_std': np.std(hit_at_1_scores),
            'hit_at_1_max': np.max(hit_at_1_scores),
            'mrr_mean': np.mean(mrr_scores),
            'mrr_std': np.std(mrr_scores),
            'mrr_max': np.max(mrr_scores),
            'response_time_mean': np.mean(response_times),
            'response_time_std': np.std(response_times),
            'response_time_max': np.max(response_times)
        }

    def _generate_parameter_comparison(self) -> Dict[str, Any]:
        """生成参数对比分析"""
        parameter_comparison = {
            'k1_optimal_ranges': {},
            'b_optimal_ranges': {},
            'delta_optimal_ranges': {}
        }

        # 按字段配置和算法组合分析最优参数范围
        for field_name in self.field_configurations:
            for alg_name in self.algorithm_configurations:
                key = f"{field_name}_{alg_name}"

                # 筛选特定配置的结果
                specific_results = [r for r in self.results
                                  if r.field_config_name == field_name and r.algorithm_name == alg_name]

                if not specific_results:
                    continue

                # 找出性能前20%的配置
                hit_at_1_scores = [r.hit_at_1 for r in specific_results]
                threshold = np.percentile(hit_at_1_scores, 80)

                top_results = [r for r in specific_results if r.hit_at_1 >= threshold]

                if top_results:
                    # k1范围
                    k1_values = [r.parameters.get('k1', 0) for r in top_results]
                    parameter_comparison['k1_optimal_ranges'][key] = {
                        'min': min(k1_values),
                        'max': max(k1_values),
                        'mean': np.mean(k1_values),
                        'std': np.std(k1_values)
                    }

                    # b范围
                    b_values = [r.parameters.get('b', 0) for r in top_results]
                    parameter_comparison['b_optimal_ranges'][key] = {
                        'min': min(b_values),
                        'max': max(b_values),
                        'mean': np.mean(b_values),
                        'std': np.std(b_values)
                    }

                    # delta范围（bm25l和bm25plus）
                    if alg_name in ['bm25l', 'bm25plus']:
                        delta_values = [r.parameters.get('delta', 0) for r in top_results]
                        parameter_comparison['delta_optimal_ranges'][key] = {
                            'min': min(delta_values),
                            'max': max(delta_values),
                            'mean': np.mean(delta_values),
                            'std': np.std(delta_values)
                        }

        return parameter_comparison

    def save_analysis(self, output_file: str) -> None:
        """保存分析结果"""
        analysis = self.generate_comprehensive_analysis()

        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(analysis, f, ensure_ascii=False, indent=2)

        print(f"💾 层次化分析结果已保存到: {output_file}")


def main():
    """主函数 - 测试层次化分析器"""
    import time

    print("🧪 测试BM25层次化分析器")

    # 创建分析器
    analyzer = HierarchicalResultAnalyzer()

    # 尝试加载测试结果
    from .ultimate_metrics_calculator import UltimateMetricsCalculator

    calculator = UltimateMetricsCalculator()

    csv_file = "evaluation/data/ultimate_test_results.csv"
    json_file = "evaluation/data/ultimate_test_results_final.json"

    if Path(csv_file).exists():
        calculator.load_results_from_csv(csv_file)
    elif Path(json_file).exists():
        calculator.load_results_from_file(json_file)
    else:
        print(f"❌ 找不到结果文件")
        return

    # 加载结果到分析器
    analyzer.load_results(calculator.results)

    # 生成综合分析
    analysis = analyzer.generate_comprehensive_analysis()

    # 打印关键结果
    print(f"\n📊 层次化分析结果:")
    print(f"   总结果数: {analysis['total_results']}")

    print(f"\n🎯 最优配置推荐:")
    for config in analysis['optimal_configurations']:
        print(f"   {config['field_configuration']}:")
        print(f"     推荐算法: {config['recommended_algorithm']}")
        print(f"     推荐参数: {config['recommended_parameters']}")
        print(f"     预期性能: Hit@1={config['expected_performance']['hit_at_1']:.1f}%, "
              f"MRR={config['expected_performance']['mrr']:.3f}")
        print(f"     置信度: {config['confidence_level']}")

    # 保存分析结果
    analysis_file = "evaluation/data/hierarchical_analysis.json"
    analyzer.save_analysis(analysis_file)

    print(f"\n🎉 层次化分析器测试完成！")
    print(f"   详细分析: {analysis_file}")


if __name__ == "__main__":
    main()