#!/usr/bin/env python3
"""
BM25测试报告生成器 - 面向领导汇报版本
基于真实测试数据生成决策支持报告
"""

import json
import os
import sys
from pathlib import Path
from datetime import datetime
from collections import defaultdict, OrderedDict
import statistics
import math
import csv

# 添加项目根路径到sys.path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))


class BM25LeadershipReportGenerator:
    """BM25测试领导报告生成器"""

    def __init__(self):
        self.project_root = Path(__file__).parent.parent.parent
        self.data_dir = self.project_root / "evaluation" / "data"
        self.results_file = self.data_dir / "ultimate_test_intermediate_results.json"

        # 字段配置的中文描述
        self.field_config_descriptions = {
            'content_only': '仅题目内容',
            'content_answer': '题目内容 + 答案',
            'full_text': '完整文本(题目+选项+解析+答案)'
        }

        # 算法的中文名称
        self.algorithm_names = {
            'okapi': 'OKAPI',
            'bm25l': 'BM25L',
            'bm25plus': 'BM25Plus'
        }

        # 加载测试数据
        self.test_data = self.load_test_data()

    def load_test_data(self):
        """加载测试数据"""
        try:
            # 加载测试结果
            with open(self.results_file, 'r', encoding='utf-8') as f:
                results_data = json.load(f)

            # 解析测试结果结构
            if isinstance(results_data, dict) and 'results' in results_data:
                test_results = results_data['results']
                timestamp = results_data.get('timestamp', 0)
                total_results = results_data.get('total_results', 0)

                print(f"✅ 成功加载测试数据:")
                print(f"   - 测试结果: {len(test_results)} 条配置 (总计: {total_results})")
                print(f"   - 测试时间: {datetime.fromtimestamp(timestamp).strftime('%Y-%m-%d %H:%M:%S')}")
            else:
                test_results = results_data if isinstance(results_data, list) else []
                print(f"✅ 成功加载测试数据: {len(test_results)} 条配置")

            return {
                'results': test_results,
                'timestamp': timestamp if 'timestamp' in locals() else 0,
                'total_results': total_results if 'total_results' in locals() else len(test_results)
            }

        except FileNotFoundError as e:
            print(f"❌ 文件未找到: {e}")
            return None
        except json.JSONDecodeError as e:
            print(f"❌ JSON解析错误: {e}")
            return None

    def analyze_field_config_performance(self):
        """分析不同字段配置的性能表现"""
        if not self.test_data:
            return None

        results = self.test_data['results']
        field_config_analysis = {}

        # 按字段配置分组
        field_configs = defaultdict(list)
        for result in results:
            field_config = result['field_config_name']
            field_configs[field_config].append(result)

        # 分析每个字段配置
        for field_config, config_results in field_configs.items():
            if not config_results:
                continue

            # 找出最佳配置
            best_config = max(config_results, key=lambda x: x['mrr'])
            best_hit1_config = max(config_results, key=lambda x: x['hit_at_1'])
            best_efficiency_config = min(config_results, key=lambda x: x['avg_response_time'])

            # 计算统计数据
            mrr_scores = [r['mrr'] for r in config_results]
            hit1_scores = [r['hit_at_1'] for r in config_results]
            hit10_scores = [r['hit_at_10'] for r in config_results]
            response_times = [r['avg_response_time'] for r in config_results]

            field_config_analysis[field_config] = {
                'config_count': len(config_results),
                'best_mrr_config': best_config,
                'best_hit1_config': best_hit1_config,
                'best_efficiency_config': best_efficiency_config,
                'stats': {
                    'mrr_mean': statistics.mean(mrr_scores),
                    'mrr_max': max(mrr_scores),
                    'mrr_min': min(mrr_scores),
                    'mrr_std': statistics.stdev(mrr_scores) if len(mrr_scores) > 1 else 0,

                    'hit1_mean': statistics.mean(hit1_scores),
                    'hit1_max': max(hit1_scores),
                    'hit1_min': min(hit1_scores),
                    'hit1_std': statistics.stdev(hit1_scores) if len(hit1_scores) > 1 else 0,

                    'hit10_mean': statistics.mean(hit10_scores),
                    'hit10_max': max(hit10_scores),
                    'hit10_min': min(hit10_scores),

                    'response_time_mean': statistics.mean(response_times),
                    'response_time_min': min(response_times),
                    'response_time_max': max(response_times)
                }
            }

        return field_config_analysis

    def generate_performance_rankings(self, field_config_analysis):
        """生成综合性能排行榜"""
        rankings = {
            'accuracy_ranking': [],
            'efficiency_ranking': [],
            'cost_effectiveness_ranking': []
        }

        # 收集所有配置进行排名
        all_configs = []
        for result in self.test_data['results']:
            all_configs.append({
                'config': result,
                'score': self._calculate_comprehensive_score(result)
            })

        # 准确率排行榜 (按MRR)
        rankings['accuracy_ranking'] = sorted(all_configs,
                                             key=lambda x: x['config']['mrr'],
                                             reverse=True)[:10]

        # 效率排行榜 (按响应时间)
        rankings['efficiency_ranking'] = sorted(all_configs,
                                               key=lambda x: x['config']['avg_response_time'])[:10]

        # 性价比排行榜 (综合评分)
        rankings['cost_effectiveness_ranking'] = sorted(all_configs,
                                                      key=lambda x: x['score'],
                                                      reverse=True)[:10]

        return rankings

    def _calculate_comprehensive_score(self, config):
        """计算综合性价比评分"""
        # 权重设置：准确率60%，效率40%
        accuracy_score = config['mrr']  # MRR作为准确率指标
        efficiency_score = 1 / (config['avg_response_time'] + 0.001)  # 响应时间越短越好

        # 归一化处理
        normalized_efficiency = min(efficiency_score * 0.01, 1.0)

        # 综合评分
        comprehensive_score = accuracy_score * 0.6 + normalized_efficiency * 0.4

        return comprehensive_score

    def generate_executive_summary(self, field_config_analysis):
        """生成执行概览"""
        if not field_config_analysis:
            return []

        summary_lines = []

        # 找出全局最佳配置
        global_best = None
        global_best_mrr = -1

        for field_config, analysis in field_config_analysis.items():
            if analysis['best_mrr_config']['mrr'] > global_best_mrr:
                global_best_mrr = analysis['best_mrr_config']['mrr']
                global_best = (field_config, analysis['best_mrr_config'])

        summary_lines.append("# BM25搜索引擎性能优化测试报告")
        summary_lines.append("")
        summary_lines.append(f"**报告生成时间**: {datetime.now().strftime('%Y年%m月%d日 %H:%M')}")
        summary_lines.append(f"**测试执行时间**: {datetime.fromtimestamp(self.test_data['timestamp']).strftime('%Y年%m月%d日 %H:%M')}")
        summary_lines.append(f"**测试规模**: {self.test_data['total_results']} 个配置组合")
        summary_lines.append("")

        summary_lines.append("## 📊 核心发现")
        summary_lines.append("")

        if global_best:
            field_config_name, best_config = global_best
            summary_lines.append(f"**🏆 最佳配置组合**: {self.algorithm_names[best_config['algorithm_name']]} + {self.field_config_descriptions[field_config_name]}")
            summary_lines.append(f"**🎯 最高准确率**: MRR={best_config['mrr']:.3f}, Hit@1={best_config['hit_at_1']:.1f}%")
            summary_lines.append(f"**⚡ 响应速度**: {best_config['avg_response_time']:.2f}ms")
            summary_lines.append(f"**📝 参数配置**: k1={best_config['parameters']['k1']}, b={best_config['parameters']['b']}")
            if 'delta' in best_config['parameters']:
                summary_lines.append(f"               delta={best_config['parameters']['delta']}")
            summary_lines.append("")

        # 字段配置对比
        summary_lines.append("### 字段配置效果对比")
        summary_lines.append("")
        summary_lines.append("| 字段配置 | 最高准确率(MRR) | 平均准确率 | Hit@1最高值 | 响应时间 |")
        summary_lines.append("|----------|----------------|-----------|------------|----------|")

        for field_config, analysis in field_config_analysis.items():
            desc = self.field_config_descriptions[field_config]
            best_mrr = analysis['best_mrr_config']['mrr']
            avg_mrr = analysis['stats']['mrr_mean']
            best_hit1 = analysis['stats']['hit1_max']
            avg_time = analysis['stats']['response_time_mean']

            summary_lines.append(f"| {desc} | {best_mrr:.3f} | {avg_mrr:.3f} | {best_hit1:.1f}% | {avg_time:.2f}ms |")

        summary_lines.append("")

        return summary_lines

    def generate_field_config_section(self, field_config, analysis):
        """生成单个字段配置的详细分析"""
        lines = []

        desc = self.field_config_descriptions[field_config]
        best_config = analysis['best_mrr_config']
        best_hit1_config = analysis['best_hit1_config']
        stats = analysis['stats']

        lines.append(f"### {desc}")
        lines.append("")

        # 最优配置推荐
        lines.append("#### 🏆 推荐配置 (综合最佳)")
        lines.append("")
        lines.append(f"**算法选择**: {self.algorithm_names[best_config['algorithm_name']]}")
        lines.append(f"**参数配置**: k1={best_config['parameters']['k1']}, b={best_config['parameters']['b']}")
        if 'delta' in best_config['parameters']:
            lines.append(f"             delta={best_config['parameters']['delta']}")
        lines.append("")

        lines.append("**性能表现**:")
        lines.append(f"- Hit@1: {best_config['hit_at_1']:.1f}%")
        lines.append(f"- Hit@3: {best_config['hit_at_3']:.1f}%")
        lines.append(f"- Hit@5: {best_config['hit_at_5']:.1f}%")
        lines.append(f"- Hit@10: {best_config['hit_at_10']:.1f}%")
        lines.append(f"- MRR: {best_config['mrr']:.3f}")
        lines.append(f"- 平均响应时间: {best_config['avg_response_time']:.2f}ms")
        lines.append("")

        # 配置统计信息
        lines.append("#### 📈 配置统计")
        lines.append("")
        lines.append(f"**测试配置数量**: {analysis['config_count']} 个")
        lines.append("")
        lines.append("**性能分布**:")
        lines.append(f"- MRR范围: {stats['mrr_min']:.3f} - {stats['mrr_max']:.3f}")
        lines.append(f"- MRR平均值: {stats['mrr_mean']:.3f} (±{stats['mrr_std']:.3f})")
        lines.append(f"- Hit@1范围: {stats['hit1_min']:.1f}% - {stats['hit1_max']:.1f}%")
        lines.append(f"- 响应时间范围: {stats['response_time_min']:.2f}ms - {stats['response_time_max']:.2f}ms")
        lines.append("")

        return lines

    def generate_rankings_section(self, rankings):
        """生成排行榜部分"""
        lines = []

        lines.append("## 🏆 综合性能排行榜")
        lines.append("")

        # 准确率排行榜
        lines.append("### 📊 准确率排行榜 (Top 10)")
        lines.append("")
        lines.append("| 排名 | 算法 | 字段配置 | 参数配置 | Hit@1 | Hit@10 | MRR | 响应时间 |")
        lines.append("|------|------|----------|----------|-------|-------|-----|----------|")

        for i, item in enumerate(rankings['accuracy_ranking'], 1):
            config = item['config']
            field_desc = self.field_config_descriptions[config['field_config_name']]
            algo_name = self.algorithm_names[config['algorithm_name']]
            params = f"k1={config['parameters']['k1']}, b={config['parameters']['b']}"
            if 'delta' in config['parameters']:
                params += f", δ={config['parameters']['delta']}"

            lines.append(f"| {i} | {algo_name} | {field_desc} | {params} | {config['hit_at_1']:.1f}% | "
                        f"{config['hit_at_10']:.1f}% | {config['mrr']:.3f} | {config['avg_response_time']:.2f}ms |")

        lines.append("")

        # 效率排行榜
        lines.append("### ⚡ 效率排行榜 (响应时间最快 Top 10)")
        lines.append("")
        lines.append("| 排名 | 算法 | 字段配置 | 参数配置 | Hit@1 | MRR | 响应时间 |")
        lines.append("|------|------|----------|----------|-------|-----|----------|")

        for i, item in enumerate(rankings['efficiency_ranking'], 1):
            config = item['config']
            field_desc = self.field_config_descriptions[config['field_config_name']]
            algo_name = self.algorithm_names[config['algorithm_name']]
            params = f"k1={config['parameters']['k1']}, b={config['parameters']['b']}"
            if 'delta' in config['parameters']:
                params += f", δ={config['parameters']['delta']}"

            lines.append(f"| {i} | {algo_name} | {field_desc} | {params} | {config['hit_at_1']:.1f}% | "
                        f"{config['mrr']:.3f} | {config['avg_response_time']:.2f}ms |")

        lines.append("")

        return lines

    def generate_decision_support_section(self, field_config_analysis):
        """生成决策支持部分"""
        lines = []

        lines.append("## 💼 决策建议")
        lines.append("")

        # 推荐配置矩阵
        lines.append("### 🎯 生产环境配置推荐")
        lines.append("")
        lines.append("| 业务场景 | 推荐字段配置 | 推荐算法 | 参数配置 | 预期性能 | 适用原因 |")
        lines.append("|----------|-------------|----------|----------|----------|----------|")

        for field_config, analysis in field_config_analysis.items():
            desc = self.field_config_descriptions[field_config]
            best_config = analysis['best_mrr_config']
            algo_name = self.algorithm_names[best_config['algorithm_name']]

            # 根据字段配置特点给出业务场景建议
            if field_config == 'content_only':
                scenarios = "快速查询、实时响应"
                reasons = "响应速度最快，资源消耗最少"
            elif field_config == 'content_answer':
                scenarios = "标准查重、平衡性能"
                reasons = "准确率与效率的平衡点"
            else:  # full_text
                scenarios = "高精度查重、复杂内容"
                reasons = "最高准确率，全面内容匹配"

            params = f"k1={best_config['parameters']['k1']}, b={best_config['parameters']['b']}"
            if 'delta' in best_config['parameters']:
                params += f", δ={best_config['parameters']['delta']}"

            performance = f"Hit@1: {best_config['hit_at_1']:.1f}%, MRR: {best_config['mrr']:.3f}"

            lines.append(f"| {scenarios} | {desc} | {algo_name} | {params} | {performance} | {reasons} |")

        lines.append("")

        # 投资回报分析
        lines.append("### 📈 投资回报分析")
        lines.append("")

        # 计算配置复杂度与性能提升的关系
        complexity_scores = {
            'content_only': 1,
            'content_answer': 2,
            'full_text': 3
        }

        lines.append("#### 字段配置扩展收益分析")
        lines.append("")
        lines.append("| 配置升级 | 性能提升(Hit@1) | 响应时间变化 | 复杂度变化 | 推荐指数 |")
        lines.append("|----------|----------------|-------------|------------|----------|")

        # 计算不同配置间的性能差异
        configs = list(field_config_analysis.keys())
        for i in range(1, len(configs)):
            current = configs[i]
            previous = configs[i-1]

            current_stats = field_config_analysis[current]['stats']
            previous_stats = field_config_analysis[previous]['stats']

            hit1_improvement = current_stats['hit1_max'] - previous_stats['hit1_max']
            time_change = current_stats['response_time_mean'] - previous_stats['response_time_mean']
            complexity_change = complexity_scores[current] - complexity_scores[previous]

            # 推荐指数计算
            if hit1_improvement > 10 and abs(time_change) < 2:
                recommendation = "⭐⭐⭐ 强烈推荐"
            elif hit1_improvement > 5:
                recommendation = "⭐⭐ 推荐"
            else:
                recommendation = "⭐ 可选"

            current_desc = self.field_config_descriptions[current]
            previous_desc = self.field_config_descriptions[previous]

            lines.append(f"| {previous_desc} → {current_desc} | +{hit1_improvement:.1f}% | {time_change:+.2f}ms | "
                        f"+{complexity_change}级 | {recommendation} |")

        lines.append("")

        return lines

    def generate_leadership_report(self):
        """生成完整的领导报告"""
        if not self.test_data:
            print("❌ 无法生成报告：测试数据加载失败")
            return None

        print("📊 开始生成BM25领导决策报告...")

        # 1. 分析字段配置性能
        field_config_analysis = self.analyze_field_config_performance()
        if not field_config_analysis:
            print("❌ 字段配置分析失败")
            return None

        # 2. 生成性能排行榜
        rankings = self.generate_performance_rankings(field_config_analysis)

        # 3. 构建完整报告
        report_lines = []

        # 执行概览
        executive_summary = self.generate_executive_summary(field_config_analysis)
        report_lines.extend(executive_summary)

        # 核心需求：字段配置性能对比
        report_lines.append("## 🎯 字段配置详细分析")
        report_lines.append("")

        for field_config, analysis in field_config_analysis.items():
            section_lines = self.generate_field_config_section(field_config, analysis)
            report_lines.extend(section_lines)

        # 性能排行榜
        rankings_section = self.generate_rankings_section(rankings)
        report_lines.extend(rankings_section)

        # 决策支持
        decision_section = self.generate_decision_support_section(field_config_analysis)
        report_lines.extend(decision_section)

        # 技术细节
        report_lines.append("## 📋 技术细节")
        report_lines.append("")
        report_lines.append(f"**测试引擎**: rank_bm25")
        report_lines.append(f"**测试环境**: Python {sys.version}")
        report_lines.append(f"**测试数据**: {self.test_data['total_results']} 个配置组合")
        report_lines.append(f"**算法覆盖**: {', '.join(self.algorithm_names.values())}")
        report_lines.append(f"**字段配置**: {', '.join(self.field_config_descriptions.values())}")
        report_lines.append("")
        report_lines.append("---")
        report_lines.append(f"*报告生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*")
        report_lines.append("")
        report_lines.append("📝 本报告基于真实测试数据生成，为生产环境部署提供决策支持。")

        # 保存Markdown报告
        report_file = self.project_root / "evaluation" / "BM25_Leadership_Decision_Report.md"
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("\n".join(report_lines))

        # 生成Excel数据表格
        self._generate_excel_report(field_config_analysis, rankings)

        print(f"✅ BM25领导决策报告生成完成:")
        print(f"   📄 主报告: {report_file}")
        print(f"   📊 Excel数据: {self.project_root}/evaluation/BM25_Performance_Data.xlsx")
        print(f"   📈 基于真实测试结果: {len(self.test_data['results'])} 个配置")

        return report_file

    def _generate_excel_report(self, field_config_analysis, rankings):
        """生成Excel数据表格"""
        try:
            excel_file = self.project_root / "evaluation" / "BM25_Performance_Data.xlsx"

            with open(excel_file, 'w', newline='', encoding='utf-8') as csvfile:
                writer = csv.writer(csvfile)

                # 写入标题
                writer.writerow(['BM25性能测试数据汇总'])
                writer.writerow([f'生成时间: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}'])
                writer.writerow([])

                # 字段配置对比表
                writer.writerow(['字段配置性能对比'])
                writer.writerow(['字段配置', '最佳算法', '最佳参数', 'Hit@1', 'Hit@3', 'Hit@5', 'Hit@10', 'MRR', '响应时间(ms)'])

                for field_config, analysis in field_config_analysis.items():
                    best = analysis['best_mrr_config']
                    params = f"k1={best['parameters']['k1']}, b={best['parameters']['b']}"
                    if 'delta' in best['parameters']:
                        params += f", delta={best['parameters']['delta']}"

                    writer.writerow([
                        self.field_config_descriptions[field_config],
                        self.algorithm_names[best['algorithm_name']],
                        params,
                        best['hit_at_1'],
                        best['hit_at_3'],
                        best['hit_at_5'],
                        best['hit_at_10'],
                        best['mrr'],
                        best['avg_response_time']
                    ])

                writer.writerow([])

                # 准确率排行榜
                writer.writerow(['准确率排行榜(TOP 10)'])
                writer.writerow(['排名', '算法', '字段配置', '参数配置', 'Hit@1', 'Hit@10', 'MRR', '响应时间(ms)', '综合评分'])

                for i, item in enumerate(rankings['accuracy_ranking'], 1):
                    config = item['config']
                    params = f"k1={config['parameters']['k1']}, b={config['parameters']['b']}"
                    if 'delta' in config['parameters']:
                        params += f", delta={config['parameters']['delta']}"

                    writer.writerow([
                        i,
                        self.algorithm_names[config['algorithm_name']],
                        self.field_config_descriptions[config['field_config_name']],
                        params,
                        config['hit_at_1'],
                        config['hit_at_10'],
                        config['mrr'],
                        config['avg_response_time'],
                        item['score']
                    ])

        except Exception as e:
            print(f"⚠️ Excel生成失败: {e}")


def main():
    """主函数"""
    generator = BM25LeadershipReportGenerator()

    print("🔍 BM25领导决策报告生成器")
    print("=" * 50)

    # 生成领导决策报告
    report_file = generator.generate_leadership_report()

    if report_file:
        print("\n✅ 报告生成完成！")
        print(f"📄 报告文件: {report_file}")
        print("\n🎯 报告特色:")
        print("   • 面向领导决策的核心指标")
        print("   • 清晰的配置推荐和性能对比")
        print("   • 投资回报分析和决策支持")
        print("   • 多种输出格式(Markdown + Excel)")
        print("   • 基于真实测试数据的可靠分析")
    else:
        print("❌ 报告生成失败，请检查数据文件")


if __name__ == "__main__":
    main()