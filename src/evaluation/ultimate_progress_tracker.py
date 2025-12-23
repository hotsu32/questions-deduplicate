#!/usr/bin/env python3
"""
BM25终极测试进度跟踪器
提供详细的进度显示、时间估算和状态监控功能
"""

import time
import json
from typing import Dict, List, Optional, Any
from pathlib import Path
from datetime import datetime, timedelta
from engines.ultimate_bm25_engine import TestConfiguration, TestResult

class UltimateProgressTracker:
    """终极测试进度跟踪器"""

    def __init__(self, total_configs: int, checkpoint_file: Optional[str] = None):
        """
        初始化进度跟踪器

        Args:
            total_configs: 总配置数量
            checkpoint_file: 检查点文件路径
        """
        self.total_configs = total_configs
        self.checkpoint_file = checkpoint_file or "checkpoints/ultimate_test_checkpoint.json"

        # 进度状态
        self.completed_configs = 0
        self.failed_configs = 0
        self.current_config = None
        self.start_time = time.time()

        # 分层进度跟踪
        self.field_progress = {}
        self.algorithm_progress = {}
        self.config_results = []

        # 创建检查点目录
        Path(self.checkpoint_file).parent.mkdir(parents=True, exist_ok=True)

        # 加载检查点
        self._load_checkpoint()

    def _load_checkpoint(self) -> None:
        """加载检查点文件"""
        try:
            if Path(self.checkpoint_file).exists():
                with open(self.checkpoint_file, 'r', encoding='utf-8') as f:
                    checkpoint = json.load(f)

                self.completed_configs = checkpoint.get('completed_configs', 0)
                self.failed_configs = checkpoint.get('failed_configs', 0)
                self.start_time = checkpoint.get('start_time', time.time())
                self.field_progress = checkpoint.get('field_progress', {})
                self.algorithm_progress = checkpoint.get('algorithm_progress', {})
                self.config_results = checkpoint.get('config_results', [])

                print(f"📂 从检查点恢复进度: {self.completed_configs}/{self.total_configs} 已完成")
        except Exception as e:
            print(f"⚠️ 无法加载检查点，从头开始: {e}")
            self.start_time = time.time()

    def _save_checkpoint(self) -> None:
        """保存检查点文件"""
        try:
            checkpoint = {
                'completed_configs': self.completed_configs,
                'failed_configs': self.failed_configs,
                'start_time': self.start_time,
                'total_configs': self.total_configs,
                'field_progress': self.field_progress,
                'algorithm_progress': self.algorithm_progress,
                'config_results': self.config_results,
                'last_update': time.time()
            }

            with open(self.checkpoint_file, 'w', encoding='utf-8') as f:
                json.dump(checkpoint, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"⚠️ 保存检查点失败: {e}")

    def start_config(self, config: TestConfiguration) -> None:
        """开始新配置测试"""
        self.current_config = config

        # 初始化字段和算法进度（如果需要）
        field_name = config.field_config.name
        alg_name = config.algorithm_config.name

        if field_name not in self.field_progress:
            self.field_progress[field_name] = {
                'total': 0, 'completed': 0, 'failed': 0
            }

        if alg_name not in self.algorithm_progress:
            self.algorithm_progress[alg_name] = {
                'total': 0, 'completed': 0, 'failed': 0
            }

    def complete_config(self, config: TestConfiguration, result: TestResult) -> None:
        """完成配置测试"""
        self.completed_configs += 1
        self.failed_configs += 0

        # 更新字段进度
        field_name = config.field_config.name
        if field_name in self.field_progress:
            self.field_progress[field_name]['completed'] += 1

        # 更新算法进度
        alg_name = config.algorithm_config.name
        if alg_name in self.algorithm_progress:
            self.algorithm_progress[alg_name]['completed'] += 1

        # 保存结果
        self.config_results.append({
            'config_id': config.id,
            'field_config': field_name,
            'algorithm': alg_name,
            'parameters': config.parameter_combination,
            'result': {
                'hit_at_1': result.hit_at_1,
                'hit_at_3': result.hit_at_3,
                'hit_at_5': result.hit_at_5,
                'hit_at_10': result.hit_at_10,
                'mrr': result.mrr,
                'avg_response_time': result.avg_response_time,
                'construction_time': result.construction_time
            }
        })

        # 保存检查点
        self._save_checkpoint()

        # 显示进度
        self._print_progress_update(config, result)

    def fail_config(self, config: TestConfiguration, error: str) -> None:
        """配置测试失败"""
        self.completed_configs += 1
        self.failed_configs += 1

        # 更新字段进度
        field_name = config.field_config.name
        if field_name in self.field_progress:
            self.field_progress[field_name]['failed'] += 1

        # 更新算法进度
        alg_name = config.algorithm_config.name
        if alg_name in self.algorithm_progress:
            self.algorithm_progress[alg_name]['failed'] += 1

        # 保存失败记录
        self.config_results.append({
            'config_id': config.id,
            'field_config': field_name,
            'algorithm': alg_name,
            'parameters': config.parameter_combination,
            'error': error
        })

        # 保存检查点
        self._save_checkpoint()

        # 显示错误信息
        print(f"❌ 配置失败: {config.id} - {error}")

    def _print_progress_update(self, config: TestConfiguration, result: TestResult) -> None:
        """打印进度更新"""
        progress_pct = self.completed_configs / self.total_configs * 100

        # 简化显示
        print(f"✅ [{self._get_progress_bar(progress_pct)}] "
              f"{self.completed_configs:4d}/{self.total_configs} ({progress_pct:5.1f}%) | "
              f"{config.field_config.name:8s} + {config.algorithm_config.name:8s} | "
              f"Hit@1: {result.hit_at_1:5.1f}% | MRR: {result.mrr:.3f} | "
              f"时间: {result.avg_response_time:6.1f}ms")

    def print_detailed_progress(self) -> None:
        """打印详细进度信息"""
        elapsed = time.time() - self.start_time
        progress_pct = self.completed_configs / self.total_configs * 100

        # 计算剩余时间
        if self.completed_configs > 0:
            avg_time_per_config = elapsed / self.completed_configs
            remaining_configs = self.total_configs - self.completed_configs
            remaining_time = avg_time_per_config * remaining_configs
        else:
            remaining_time = float('inf')

        print(f"\n{'='*80}")
        print(f"🚀 BM25终极测试进度报告 (v2.0 Ultimate)")
        print(f"{'='*80}")
        print(f"总进度：[{self._get_progress_bar(progress_pct)}] "
              f"{self.completed_configs}/{self.total_configs} ({progress_pct:.1f}%)")
        print(f"⏱️ 已用时间：{self._format_time(elapsed)} | "
              f"预计剩余：{self._format_time(remaining_time)}")
        print(f"📊 成功：{self.completed_configs - self.failed_configs} | "
              f"失败：{self.failed_configs} | "
              f"成功率：{(self.completed_configs - self.failed_configs) / self.completed_configs * 100:.1f}%")

        # 字段配置进度
        print(f"\n📁 字段配置进度：")
        for field_name, progress in self.field_progress.items():
            total = progress.get('completed', 0) + progress.get('failed', 0)
            completed = progress.get('completed', 0)
            pct = (completed / total * 100) if total > 0 else 0
            status = "✅" if pct >= 100 else "🔄" if pct > 0 else "⏳"
            print(f"  {status} {field_name:12s}: [{self._get_progress_bar(pct, 20)}] "
                  f"{completed:4d}/{total:4d} ({pct:5.1f}%)")

        # 算法变体进度
        print(f"\n🧮 算法变体进度：")
        for alg_name, progress in self.algorithm_progress.items():
            total = progress.get('completed', 0) + progress.get('failed', 0)
            completed = progress.get('completed', 0)
            pct = (completed / total * 100) if total > 0 else 0
            status = "✅" if pct >= 100 else "🔄" if pct > 0 else "⏳"
            print(f"  {status} {alg_name:12s}: [{self._get_progress_bar(pct, 20)}] "
                  f"{completed:4d}/{total:4d} ({pct:5.1f}%)")

        # 当前测试状态
        if self.current_config:
            print(f"\n🔧 当前测试：{self.current_config.field_config.name} + "
                  f"{self.current_config.algorithm_config.name}")
            params_str = ", ".join([f"{k}={v}" for k, v in self.current_config.parameter_combination.items()])
            print(f"   参数：{params_str}")

        print(f"{'='*80}")

    def _get_progress_bar(self, percentage: float, width: int = 40) -> str:
        """生成进度条"""
        filled = int(width * percentage / 100)
        bar = "█" * filled + "▒" * (width - filled)
        return bar

    def _format_time(self, seconds: float) -> str:
        """格式化时间"""
        if seconds == float('inf'):
            return "计算中..."

        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        seconds = int(seconds % 60)

        if hours > 0:
            return f"{hours}小时{minutes}分钟"
        elif minutes > 0:
            return f"{minutes}分钟{seconds}秒"
        else:
            return f"{seconds}秒"

    def is_completed(self) -> bool:
        """检查是否完成所有测试"""
        return self.completed_configs >= self.total_configs

    def get_completed_results(self) -> List[Dict[str, Any]]:
        """获取已完成的结果"""
        return [result for result in self.config_results if 'result' in result]

    def get_best_results_by_field(self) -> Dict[str, Dict[str, Any]]:
        """获取每个字段配置的最佳结果"""
        best_results = {}

        for result in self.get_completed_results():
            field_name = result['field_config']

            if field_name not in best_results:
                best_results[field_name] = result

            # 比较Hit@1
            if result['result']['hit_at_1'] > best_results[field_name]['result']['hit_at_1']:
                best_results[field_name] = result

        return best_results

    def save_progress_summary(self, output_file: str) -> None:
        """保存进度摘要"""
        summary = {
            'timestamp': datetime.now().isoformat(),
            'total_configs': self.total_configs,
            'completed_configs': self.completed_configs,
            'failed_configs': self.failed_configs,
            'progress_percentage': self.completed_configs / self.total_configs * 100,
            'elapsed_time': time.time() - self.start_time,
            'field_progress': self.field_progress,
            'algorithm_progress': self.algorithm_progress,
            'best_results_by_field': self.get_best_results_by_field()
        }

        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        print(f"💾 进度摘要已保存到: {output_file}")


class ProgressDisplayManager:
    """进度显示管理器"""

    @staticmethod
    def print_test_start_info(total_configs: int, total_queries: int):
        """打印测试开始信息"""
        print(f"""
╔═══════════════════════════════════════════════════════════════╗
║                🚀 BM25终极测试启动 (v2.0 Ultimate)             ║
╠═══════════════════════════════════════════════════════════════╣
║ 测试类型: 索引查询字段一致性测试                              ║
║ 总配置数: {total_configs:<4d}                                         ║
║ 每配置查询: {total_queries:<4d} 个                                     ║
║ 总搜索次数: {total_configs * total_queries:<7d}                             ║
║                                                               ║
║ 核心创新:                                                      ║
║ • 索引和查询使用相同字段配置                                  ║
║ • 包含bm25l和bm25plus算法变体                                 ║
║ • 全面的参数空间探索                                          ║
╚═══════════════════════════════════════════════════════════════╝

开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
日志文件: logs/ultimate_test.log
结果文件: evaluation/data/ultimate_test_results.csv
检查点: checkpoints/ultimate_test_checkpoint.json

开始测试... (按Ctrl+C可安全中断并保存进度)
        """)


def main():
    """主函数 - 测试进度跟踪器"""
    print("🧪 测试BM25终极进度跟踪器")

    # 创建进度跟踪器
    tracker = UltimateProgressTracker(total_configs=426)

    # 模拟一些测试进度
    from ..config.ultimate_test_config import UltimateTestConfigurationManager
    config_manager = UltimateTestConfigurationManager()
    configs = config_manager.generate_test_matrix()[:10]  # 只测试前10个

    print("🎯 开始模拟测试进度...")

    for i, config in enumerate(configs):
        # 开始配置
        tracker.start_config(config)

        # 模拟测试执行
        time.sleep(0.1)  # 模拟执行时间

        # 创建模拟结果
        from ..engines.ultimate_bm25_engine import TestResult
        mock_result = TestResult(
            config_id=config.id,
            field_config_name=config.field_config.name,
            algorithm_name=config.algorithm_config.name,
            parameters=config.parameter_combination,
            hit_at_1=85.0 + i * 0.5,
            hit_at_3=90.0 + i * 0.3,
            hit_at_5=92.0 + i * 0.2,
            hit_at_10=95.0 + i * 0.1,
            mrr=0.85 + i * 0.01,
            avg_response_time=200.0 + i * 2,
            construction_time=30.0
        )

        # 完成配置
        tracker.complete_config(config, mock_result)

        # 每隔几个配置显示详细进度
        if i % 3 == 0:
            tracker.print_detailed_progress()

    # 显示最终进度
    tracker.print_detailed_progress()

    # 保存摘要
    tracker.save_progress_summary("evaluation/data/progress_summary.json")

    print(f"\n🎉 进度跟踪器测试完成！")


if __name__ == "__main__":
    main()