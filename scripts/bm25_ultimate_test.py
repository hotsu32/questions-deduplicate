#!/usr/bin/env python3
"""
BM25终极性能测试脚本
执行最全面的BM25算法和参数组合测试，提供精确的配置指导
"""

import sys
import os
import time
import json
import logging
from pathlib import Path
from typing import List, Dict, Any

# 添加项目路径
project_root = Path(__file__).parent.parent  # 获取项目根目录
sys.path.insert(0, str(project_root / "src"))

from config.data_sampler import HierarchicalDataSampler
from config.ultimate_test_config import UltimateTestConfigurationManager
from engines.ultimate_bm25_engine import (
    UltimateBM25Engine, TestQuery, TestResult,
    create_ultimate_engine, load_questions_from_json
)
from evaluation.ultimate_progress_tracker import (
    UltimateProgressTracker, ProgressDisplayManager
)

# 设置日志
log_file = project_root / 'logs' / 'ultimate_test.log'
log_file.parent.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file, encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class BM25UltimateTestRunner:
    """BM25终极测试执行器"""

    def __init__(self, data_file: str, index_size: int = 3000, query_size: int = 200):
        """
        初始化测试执行器

        Args:
            data_file: 数据文件路径
            index_size: 索引集大小
            query_size: 查询集大小
        """
        self.data_file = data_file
        self.index_size = index_size
        self.query_size = query_size

        # 创建目录
        (project_root / "logs").mkdir(exist_ok=True)
        (project_root / "evaluation/data").mkdir(parents=True, exist_ok=True)
        (project_root / "checkpoints").mkdir(exist_ok=True)

        # 初始化组件
        self.config_manager = UltimateTestConfigurationManager()
        self.progress_tracker = None

        # 数据集
        self.index_questions = []
        self.query_questions = []

        # 项目根目录
        self.project_root = project_root

    def prepare_datasets(self) -> None:
        """准备测试数据集"""
        logger.info("🎯 准备测试数据集...")

        # 加载完整数据集
        all_questions = load_questions_from_json(self.data_file)

        # 分层采样
        sampler = HierarchicalDataSampler(
            all_questions,
            index_size=self.index_size,
            query_size=self.query_size
        )

        self.index_questions, self.query_questions = sampler.sample_datasets()

        # 保存采样数据
        self._save_sampled_data()

        logger.info(f"✅ 数据集准备完成")
        logger.info(f"   索引集: {len(self.index_questions)} 个题目")
        logger.info(f"   查询集: {len(self.query_questions)} 个题目")

    def _save_sampled_data(self) -> None:
        """保存采样数据"""
        output_dir = "evaluation/data"

        # 保存索引集
        index_file = Path(output_dir) / "ultimate_test_index_set.json"
        with open(index_file, 'w', encoding='utf-8') as f:
            json.dump({'questions': self.index_questions}, f, ensure_ascii=False, indent=2)

        # 保存查询集
        query_file = Path(output_dir) / "ultimate_test_query_set.json"
        with open(query_file, 'w', encoding='utf-8') as f:
            json.dump({'questions': self.query_questions}, f, ensure_ascii=False, indent=2)

        logger.info(f"💾 采样数据已保存到 {output_dir}")

    def generate_test_queries(self, field_config) -> List[TestQuery]:
        """
        根据字段配置生成测试查询

        Args:
            field_config: 字段配置

        Returns:
            测试查询列表
        """
        queries = []

        for i, question in enumerate(self.query_questions):
            # 根据字段配置构建查询文本
            query_text = UltimateBM25Engine.build_query_text_static(question, field_config)

            query = TestQuery(
                id=f"query_{i:04d}",
                text=query_text,
                source_question_id=question['id'],
                field_config_name=field_config.name,
                metadata=question.get('metadata', {})
            )

            queries.append(query)

        return queries

    def execute_single_configuration(self, config) -> TestResult:
        """
        执行单个配置测试

        Args:
            config: 测试配置

        Returns:
            测试结果
        """
        try:
            # 创建引擎
            engine = create_ultimate_engine(
                self.index_questions,
                config.field_config,
                config.algorithm_config,
                config.parameter_combination
            )

            # 生成查询
            queries = self.generate_test_queries(config.field_config)

            # 执行测试
            metrics = engine.test_queries(queries)

            # 构建结果
            result = TestResult(
                config_id=config.id,
                field_config_name=config.field_config.name,
                algorithm_name=config.algorithm_config.name,
                parameters=config.parameter_combination,
                hit_at_1=metrics['hit_at_1'],
                hit_at_3=metrics['hit_at_3'],
                hit_at_5=metrics['hit_at_5'],
                hit_at_10=metrics['hit_at_10'],
                mrr=metrics['mrr'],
                avg_response_time=metrics['avg_response_time'],
                construction_time=metrics['construction_time']
            )

            return result

        except Exception as e:
            logger.error(f"配置测试失败 {config.id}: {e}")
            raise

    def run_comprehensive_test(self, resume: bool = False) -> List[TestResult]:
        """
        运行全面测试

        Args:
            resume: 是否从检查点恢复

        Returns:
            所有测试结果
        """
        logger.info("🚀 开始BM25终极性能测试")

        # 准备数据集
        if not self.index_questions:
            self.prepare_datasets()

        # 生成测试配置矩阵
        configurations = self.config_manager.generate_test_matrix()
        total_configs = len(configurations)

        logger.info(f"📋 测试计划:")
        logger.info(f"   配置总数: {total_configs}")
        logger.info(f"   索引题目: {len(self.index_questions)}")
        logger.info(f"   查询题目: {len(self.query_questions)}")
        logger.info(f"   总搜索次数: {total_configs * len(self.query_questions)}")

        # 显示测试开始信息
        ProgressDisplayManager.print_test_start_info(
            total_configs, len(self.query_questions)
        )

        # 创建进度跟踪器
        checkpoint_file = "checkpoints/ultimate_test_checkpoint.json"
        self.progress_tracker = UltimateProgressTracker(total_configs, checkpoint_file)

        # 如果不恢复，清除旧的检查点
        if not resume and Path(checkpoint_file).exists():
            Path(checkpoint_file).unlink()
            logger.info("🗑️ 清除旧检查点文件")

        # 确定要测试的配置
        if resume:
            completed_count = self.progress_tracker.completed_configs
            configurations_to_test = configurations[completed_count:]
            logger.info(f"📂 从检查点恢复，跳过已完成的 {completed_count} 个配置")
        else:
            configurations_to_test = configurations
            logger.info("🆕 开始全新的测试")

        logger.info(f"🔧 待测试配置: {len(configurations_to_test)} 个")

        # 执行测试
        results = []
        start_time = time.time()

        for i, config in enumerate(configurations_to_test):
            try:
                # 开始配置测试
                self.progress_tracker.start_config(config)

                # 执行测试
                result = self.execute_single_configuration(config)
                results.append(result)

                # 完成配置
                self.progress_tracker.complete_config(config, result)

                # 定期显示详细进度
                if (i + 1) % 10 == 0 or i == len(configurations_to_test) - 1:
                    self.progress_tracker.print_detailed_progress()

                # 定期保存中间结果
                if (i + 1) % 50 == 0:
                    self._save_intermediate_results(results)

            except Exception as e:
                logger.error(f"配置 {config.id} 执行失败: {e}")
                self.progress_tracker.fail_config(config, str(e))
                continue

        # 计算总耗时
        total_time = time.time() - start_time
        total_searches = len(configurations_to_test) * len(self.query_questions)

        # 显示最终统计
        logger.info(f"\n🎉 BM25终极测试完成！")
        logger.info(f"   总耗时: {total_time/3600:.2f} 小时")
        logger.info(f"   测试配置: {len(results)} 个")
        logger.info(f"   总搜索次数: {total_searches} 次")
        logger.info(f"   平均每配置: {total_time/len(results):.1f} 秒")
        logger.info(f"   平均搜索速度: {total_searches/total_time:.1f} 次/秒")

        # 保存最终结果
        self._save_final_results(results)
        self._save_detailed_results()

        return results

    def _save_intermediate_results(self, results: List[TestResult]) -> None:
        """保存中间结果"""
        output_file = "evaluation/data/ultimate_test_intermediate_results.json"

        # 转换为可序列化格式
        serializable_results = []
        for result in results:
            serializable_results.append({
                'config_id': result.config_id,
                'field_config_name': result.field_config_name,
                'algorithm_name': result.algorithm_name,
                'parameters': result.parameters,
                'hit_at_1': result.hit_at_1,
                'hit_at_3': result.hit_at_3,
                'hit_at_5': result.hit_at_5,
                'hit_at_10': result.hit_at_10,
                'mrr': result.mrr,
                'avg_response_time': result.avg_response_time,
                'construction_time': result.construction_time
            })

        data = {
            'timestamp': time.time(),
            'total_results': len(results),
            'results': serializable_results
        }

        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def _save_final_results(self, results: List[TestResult]) -> None:
        """保存最终结果"""
        output_file = "evaluation/data/ultimate_test_results.json"
        self._save_intermediate_results(results)

        # 另存为最终结果文件
        final_file = "evaluation/data/ultimate_test_results_final.json"
        Path(output_file).rename(final_file)

        logger.info(f"💾 最终结果已保存到: {final_file}")

    def _save_detailed_results(self) -> None:
        """保存详细结果到CSV"""
        import csv

        # 获取所有已完成的结果
        completed_results = self.progress_tracker.get_completed_results()

        if not completed_results:
            logger.warning("没有可保存的测试结果")
            return

        # CSV字段
        fieldnames = [
            'config_id', 'field_config', 'algorithm', 'k1', 'b', 'epsilon', 'delta',
            'hit_at_1', 'hit_at_3', 'hit_at_5', 'hit_at_10', 'mrr',
            'avg_response_time', 'construction_time'
        ]

        # 保存CSV
        csv_file = "evaluation/data/ultimate_test_results.csv"
        with open(csv_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            for result in completed_results:
                row = {
                    'config_id': result['config_id'],
                    'field_config': result['field_config'],
                    'algorithm': result['algorithm'],
                    'k1': result['parameters'].get('k1', ''),
                    'b': result['parameters'].get('b', ''),
                    'epsilon': result['parameters'].get('epsilon', ''),
                    'delta': result['parameters'].get('delta', ''),
                    'hit_at_1': result['result']['hit_at_1'],
                    'hit_at_3': result['result']['hit_at_3'],
                    'hit_at_5': result['result']['hit_at_5'],
                    'hit_at_10': result['result']['hit_at_10'],
                    'mrr': result['result']['mrr'],
                    'avg_response_time': result['result']['avg_response_time'],
                    'construction_time': result['result']['construction_time']
                }
                writer.writerow(row)

        logger.info(f"💾 CSV结果已保存到: {csv_file}")


def main():
    """主函数"""
    # 解析命令行参数
    import argparse

    parser = argparse.ArgumentParser(description='BM25终极性能测试')
    parser.add_argument('--data', default='/Users/Zhuanz/Documents/questionbank_system/question-deduplication-tool/data/processed/1_processed.json',
                       help='数据文件路径')
    parser.add_argument('--index-size', type=int, default=3000,
                       help='索引集大小')
    parser.add_argument('--query-size', type=int, default=200,
                       help='查询集大小')
    parser.add_argument('--resume', action='store_true',
                       help='从检查点恢复测试')

    args = parser.parse_args()

    # 检查数据文件
    if not Path(args.data).exists():
        logger.error(f"数据文件不存在: {args.data}")
        sys.exit(1)

    try:
        # 创建测试执行器
        runner = BM25UltimateTestRunner(
            data_file=args.data,
            index_size=args.index_size,
            query_size=args.query_size
        )

        # 运行测试
        results = runner.run_comprehensive_test(resume=args.resume)

        logger.info(f"🎊 测试完成！获得 {len(results)} 个测试结果")
        logger.info("📄 可以运行结果分析器生成详细报告")

    except KeyboardInterrupt:
        logger.info("\n⚠️ 用户中断测试，进度已保存")
        logger.info("💾 使用 --resume 参数可以继续测试")
    except Exception as e:
        logger.error(f"❌ 测试执行失败: {e}")
        raise


if __name__ == "__main__":
    main()