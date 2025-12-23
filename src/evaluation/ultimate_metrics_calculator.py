#!/usr/bin/env python3
"""
BM25终极测试指标计算器
提供详细的性能指标计算和分析功能
"""

import json
import csv
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Tuple, Optional
from pathlib import Path
from ..engines.ultimate_bm25_engine import TestResult

class UltimateMetricsCalculator:
    """终极测试指标计算器"""

    def __init__(self):
        self.results = []
        self.analysis_cache = {}

    def load_results_from_file(self, file_path: str) -> None:
        """从文件加载测试结果"""
        print(f"📂 加载测试结果: {file_path}")

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            if 'results' in data:
                # 从详细JSON文件加载
                for result_data in data['results']:
                    result = TestResult(
                        config_id=result_data['config_id'],
                        field_config_name=result_data['field_config_name'],
                        algorithm_name=result_data['algorithm_name'],
                        parameters=result_data['parameters'],
                        hit_at_1=result_data['hit_at_1'],
                        hit_at_3=result_data['hit_at_3'],
                        hit_at_5=result_data['hit_at_5'],
                        hit_at_10=result_data['hit_at_10'],
                        mrr=result_data['mrr'],
                        avg_response_time=result_data['avg_response_time'],
                        construction_time=result_data['construction_time']
                    )
                    self.results.append(result)

            elif len(data) > 0 and 'config_id' in data[0]:
                # 从中间结果文件加载
                for result_data in data:
                    if 'result' in result_data:
                        # 从检查点文件加载
                        result_info = result_data['result']
                        result = TestResult(
                            config_id=result_data['config_id'],
                            field_config_name=result_data['field_config'],
                            algorithm_name=result_data['algorithm'],
                            parameters=result_data['parameters'],
                            hit_at_1=result_info['hit_at_1'],
                            hit_at_3=result_info['hit_at_3'],
                            hit_at_5=result_info['hit_at_5'],
                            hit_at_10=result_info['hit_at_10'],
                            mrr=result_info['mrr'],
                            avg_response_time=result_info['avg_response_time'],
                            construction_time=result_info['construction_time']
                        )
                        self.results.append(result)

            else:
                raise ValueError("无法识别的数据格式")

            print(f"✅ 成功加载 {len(self.results)} 个测试结果")

        except Exception as e:
            print(f"❌ 加载失败: {e}")
            raise

    def load_results_from_csv(self, csv_file: str) -> None:
        """从CSV文件加载测试结果"""
        print(f"📂 从CSV加载测试结果: {csv_file}")

        try:
            df = pd.read_csv(csv_file)

            self.results = []
            for _, row in df.iterrows():
                # 构建参数字典
                parameters = {}
                for param in ['k1', 'b', 'epsilon', 'delta']:
                    if pd.notna(row[param]) and row[param] != '':
                        parameters[param] = float(row[param])

                result = TestResult(
                    config_id=row['config_id'],
                    field_config_name=row['field_config'],
                    algorithm_name=row['algorithm'],
                    parameters=parameters,
                    hit_at_1=float(row['hit_at_1']),
                    hit_at_3=float(row['hit_at_3']),
                    hit_at_5=float(row['hit_at_5']),
                    hit_at_10=float(row['hit_at_10']),
                    mrr=float(row['mrr']),
                    avg_response_time=float(row['avg_response_time']),
                    construction_time=float(row['construction_time'])
                )
                self.results.append(result)

            print(f"✅ 成功加载 {len(self.results)} 个测试结果")

        except Exception as e:
            print(f"❌ CSV加载失败: {e}")
            raise

    def calculate_basic_statistics(self) -> Dict[str, Any]:
        """计算基础统计信息"""
        if not self.results:
            return {}

        hit_at_1_scores = [r.hit_at_1 for r in self.results]
        hit_at_3_scores = [r.hit_at_3 for r in self.results]
        hit_at_5_scores = [r.hit_at_5 for r in self.results]
        hit_at_10_scores = [r.hit_at_10 for r in self.results]
        mrr_scores = [r.mrr for r in self.results]
        response_times = [r.avg_response_time for r in self.results]

        stats = {
            'total_configurations': len(self.results),
            'hit_at_1': {
                'mean': np.mean(hit_at_1_scores),
                'std': np.std(hit_at_1_scores),
                'min': np.min(hit_at_1_scores),
                'max': np.max(hit_at_1_scores),
                'median': np.median(hit_at_1_scores)
            },
            'hit_at_3': {
                'mean': np.mean(hit_at_3_scores),
                'std': np.std(hit_at_3_scores),
                'min': np.min(hit_at_3_scores),
                'max': np.max(hit_at_3_scores),
                'median': np.median(hit_at_3_scores)
            },
            'hit_at_5': {
                'mean': np.mean(hit_at_5_scores),
                'std': np.std(hit_at_5_scores),
                'min': np.min(hit_at_5_scores),
                'max': np.max(hit_at_5_scores),
                'median': np.median(hit_at_5_scores)
            },
            'hit_at_10': {
                'mean': np.mean(hit_at_10_scores),
                'std': np.std(hit_at_10_scores),
                'min': np.min(hit_at_10_scores),
                'max': np.max(hit_at_10_scores),
                'median': np.median(hit_at_10_scores)
            },
            'mrr': {
                'mean': np.mean(mrr_scores),
                'std': np.std(mrr_scores),
                'min': np.min(mrr_scores),
                'max': np.max(mrr_scores),
                'median': np.median(mrr_scores)
            },
            'response_time': {
                'mean': np.mean(response_times),
                'std': np.std(response_times),
                'min': np.min(response_times),
                'max': np.max(response_times),
                'median': np.median(response_times)
            }
        }

        return stats

    def analyze_by_field_configuration(self) -> Dict[str, Dict[str, Any]]:
        """按字段配置分析结果"""
        field_analysis = {}

        for result in self.results:
            field_name = result.field_config_name

            if field_name not in field_analysis:
                field_analysis[field_name] = {
                    'total_configurations': 0,
                    'results': [],
                    'algorithms': {}
                }

            field_analysis[field_name]['total_configurations'] += 1
            field_analysis[field_name]['results'].append(result)

            # 按算法分组
            alg_name = result.algorithm_name
            if alg_name not in field_analysis[field_name]['algorithms']:
                field_analysis[field_name]['algorithms'][alg_name] = []

            field_analysis[field_name]['algorithms'][alg_name].append(result)

        # 计算每个字段配置的统计信息
        for field_name, field_data in field_analysis.items():
            field_results = field_data['results']

            # 计算字段级统计
            hit_at_1_scores = [r.hit_at_1 for r in field_results]
            mrr_scores = [r.mrr for r in field_results]
            response_times = [r.avg_response_time for r in field_results]

            field_data['statistics'] = {
                'hit_at_1_mean': np.mean(hit_at_1_scores),
                'hit_at_1_std': np.std(hit_at_1_scores),
                'hit_at_1_max': np.max(hit_at_1_scores),
                'mrr_mean': np.mean(mrr_scores),
                'mrr_std': np.std(mrr_scores),
                'mrr_max': np.max(mrr_scores),
                'response_time_mean': np.mean(response_times),
                'response_time_std': np.std(response_times)
            }

            # 找出每种算法的最佳配置
            field_data['best_by_algorithm'] = {}
            for alg_name, alg_results in field_data['algorithms'].items():
                best_result = max(alg_results, key=lambda r: r.hit_at_1)
                field_data['best_by_algorithm'][alg_name] = best_result

            # 找出全局最佳配置
            field_data['best_overall'] = max(field_results, key=lambda r: r.hit_at_1)

        return field_analysis

    def analyze_by_algorithm(self) -> Dict[str, Dict[str, Any]]:
        """按算法分析结果"""
        algorithm_analysis = {}

        for result in self.results:
            alg_name = result.algorithm_name

            if alg_name not in algorithm_analysis:
                algorithm_analysis[alg_name] = {
                    'total_configurations': 0,
                    'results': [],
                    'field_configs': {}
                }

            algorithm_analysis[alg_name]['total_configurations'] += 1
            algorithm_analysis[alg_name]['results'].append(result)

            # 按字段配置分组
            field_name = result.field_config_name
            if field_name not in algorithm_analysis[alg_name]['field_configs']:
                algorithm_analysis[alg_name]['field_configs'][field_name] = []

            algorithm_analysis[alg_name]['field_configs'][field_name].append(result)

        # 计算每个算法的统计信息
        for alg_name, alg_data in algorithm_analysis.items():
            alg_results = alg_data['results']

            hit_at_1_scores = [r.hit_at_1 for r in alg_results]
            mrr_scores = [r.mrr for r in alg_results]

            alg_data['statistics'] = {
                'hit_at_1_mean': np.mean(hit_at_1_scores),
                'hit_at_1_std': np.std(hit_at_1_scores),
                'hit_at_1_max': np.max(hit_at_1_scores),
                'mrr_mean': np.mean(mrr_scores),
                'mrr_std': np.std(mrr_scores),
                'mrr_max': np.max(mrr_scores)
            }

            # 找出每种字段配置的最佳配置
            alg_data['best_by_field'] = {}
            for field_name, field_results in alg_data['field_configs'].items():
                best_result = max(field_results, key=lambda r: r.hit_at_1)
                alg_data['best_by_field'][field_name] = best_result

            # 找出全局最佳配置
            alg_data['best_overall'] = max(alg_results, key=lambda r: r.hit_at_1)

        return algorithm_analysis

    def find_top_configurations(self, top_n: int = 20) -> List[TestResult]:
        """找出Top-N配置"""
        sorted_results = sorted(self.results, key=lambda r: r.hit_at_1, reverse=True)
        return sorted_results[:top_n]

    def calculate_parameter_sensitivity(self) -> Dict[str, Dict[str, float]]:
        """计算参数敏感性"""
        sensitivity = {}

        # 按算法分组分析参数影响
        for result in self.results:
            alg_name = result.algorithm_name
            field_name = result.field_config_name

            key = f"{alg_name}_{field_name}"
            if key not in sensitivity:
                sensitivity[key] = {
                    'k1_values': [],
                    'b_values': [],
                    'hit_at_1_scores': [],
                    'mrr_scores': []
                }

            sensitivity[key]['k1_values'].append(result.parameters.get('k1', 0))
            sensitivity[key]['b_values'].append(result.parameters.get('b', 0))
            sensitivity[key]['hit_at_1_scores'].append(result.hit_at_1)
            sensitivity[key]['mrr_scores'].append(result.mrr)

        # 计算相关性
        for key, data in sensitivity.items():
            if len(data['k1_values']) > 1:
                data['k1_hit1_correlation'] = np.corrcoef(data['k1_values'], data['hit_at_1_scores'])[0, 1]
                data['b_hit1_correlation'] = np.corrcoef(data['b_values'], data['hit_at_1_scores'])[0, 1]
                data['k1_mrr_correlation'] = np.corrcoef(data['k1_values'], data['mrr_scores'])[0, 1]
                data['b_mrr_correlation'] = np.corrcoef(data['b_values'], data['mrr_scores'])[0, 1]
            else:
                data['k1_hit1_correlation'] = 0
                data['b_hit1_correlation'] = 0
                data['k1_mrr_correlation'] = 0
                data['b_mrr_correlation'] = 0

        return sensitivity

    def generate_summary_report(self) -> Dict[str, Any]:
        """生成综合分析报告"""
        print("📊 生成综合分析报告...")

        if not self.results:
            print("❌ 没有测试结果可供分析")
            return {}

        # 基础统计
        basic_stats = self.calculate_basic_statistics()

        # 按字段配置分析
        field_analysis = self.analyze_by_field_configuration()

        # 按算法分析
        algorithm_analysis = self.analyze_by_algorithm()

        # Top配置
        top_configs = self.find_top_configurations(10)

        # 参数敏感性
        parameter_sensitivity = self.calculate_parameter_sensitivity()

        report = {
            'timestamp': time.time(),
            'total_results': len(self.results),
            'basic_statistics': basic_stats,
            'field_configuration_analysis': field_analysis,
            'algorithm_analysis': algorithm_analysis,
            'top_configurations': [
                {
                    'rank': i + 1,
                    'config_id': result.config_id,
                    'field_config': result.field_config_name,
                    'algorithm': result.algorithm_name,
                    'parameters': result.parameters,
                    'hit_at_1': result.hit_at_1,
                    'hit_at_3': result.hit_at_3,
                    'hit_at_5': result.hit_at_5,
                    'hit_at_10': result.hit_at_10,
                    'mrr': result.mrr,
                    'response_time': result.avg_response_time
                }
                for i, result in enumerate(top_configs)
            ],
            'parameter_sensitivity': parameter_sensitivity,
            'best_by_field': {
                field_name: {
                    'algorithm': field_data['best_overall'].algorithm_name,
                    'parameters': field_data['best_overall'].parameters,
                    'hit_at_1': field_data['best_overall'].hit_at_1,
                    'mrr': field_data['best_overall'].mrr,
                    'response_time': field_data['best_overall'].avg_response_time
                }
                for field_name, field_data in field_analysis.items()
            }
        }

        return report

    def save_analysis_report(self, output_file: str) -> None:
        """保存分析报告"""
        report = self.generate_summary_report()

        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        print(f"💾 分析报告已保存到: {output_file}")


def main():
    """主函数 - 测试指标计算器"""
    import time

    print("🧪 测试BM25终极指标计算器")

    # 创建计算器
    calculator = UltimateMetricsCalculator()

    # 尝试从CSV加载结果
    csv_file = "evaluation/data/ultimate_test_results.csv"
    json_file = "evaluation/data/ultimate_test_results_final.json"

    if Path(csv_file).exists():
        calculator.load_results_from_csv(csv_file)
    elif Path(json_file).exists():
        calculator.load_results_from_file(json_file)
    else:
        print(f"❌ 找不到结果文件")
        print(f"   期望文件: {csv_file} 或 {json_file}")
        return

    # 生成分析报告
    report = calculator.generate_summary_report()

    # 打印关键信息
    print(f"\n📊 分析结果摘要:")
    print(f"   总配置数: {report['total_results']}")

    print(f"\n🏆 按字段配置的最佳配置:")
    for field_name, best_config in report['best_by_field'].items():
        print(f"   {field_name}:")
        print(f"     算法: {best_config['algorithm']}")
        print(f"     参数: {best_config['parameters']}")
        print(f"     Hit@1: {best_config['hit_at_1']:.1f}%")
        print(f"     MRR: {best_config['mrr']:.3f}")

    print(f"\n🎯 Top 5 配置:")
    for i, config in enumerate(report['top_configurations'][:5]):
        print(f"   {i+1}. {config['field_config']} + {config['algorithm']}")
        print(f"      参数: {config['parameters']}")
        print(f"      Hit@1: {config['hit_at_1']:.1f}%, MRR: {config['mrr']:.3f}")

    # 保存报告
    analysis_file = "evaluation/data/ultimate_test_analysis.json"
    calculator.save_analysis_report(analysis_file)

    print(f"\n🎉 指标计算器测试完成！")
    print(f"   详细报告: {analysis_file}")


if __name__ == "__main__":
    main()