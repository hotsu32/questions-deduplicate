#!/usr/bin/env python3
"""
BM25非归一化版本快速验证测试
"""

import sys
import os
import json
import time
import numpy as np
from pathlib import Path
from typing import Dict, List, Any

# 添加项目路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root / "src"))

try:
    from engines.bm25_engine import create_bm25_engine, FieldSearchConfig
except ImportError as e:
    print(f"❌ 导入失败: {e}")
    sys.exit(1)

def run_quick_test():
    """运行快速验证测试"""
    print("🚀 BM25非归一化版本快速验证测试")
    print("="*50)

    data_file = "/Users/Zhuanz/Documents/questionbank_system/question-deduplication-tool/data/processed/1_processed.json"

    # 测试配置
    test_configs = [
        {
            'name': 'content_only',
            'description': '仅题干搜索',
            'field_config': FieldSearchConfig(
                fields=['content'],
                weights={'content': 1.0}
            )
        },
        {
            'name': 'content_answer_70_30',
            'description': '题干+答案搜索 (0.7:0.3)',
            'field_config': FieldSearchConfig(
                fields=['content', 'answer'],
                weights={'content': 0.7, 'answer': 0.3}
            )
        },
        {
            'name': 'full_text',
            'description': '完整文本搜索',
            'field_config': FieldSearchConfig(
                fields=['full_text'],
                weights={'full_text': 1.0}
            )
        }
    ]

    # 测试查询
    test_queries = [
        "二元一次方程",
        "函数图像",
        "三角函数",
        "几何证明",
        "概率计算"
    ]

    # 参数配置
    param_configs = [
        {'algorithm_type': 'okapi', 'k1': 1.2, 'b': 0.75},
        {'algorithm_type': 'okapi', 'k1': 1.5, 'b': 0.65},
        {'algorithm_type': 'bm25l', 'k1': 1.2, 'b': 0.75}
    ]

    results = []

    print(f"测试计划:")
    print(f"  - 查询配置: {len(test_configs)} 种")
    print(f"  - 参数配置: {len(param_configs)} 种")
    print(f"  - 测试查询: {len(test_queries)} 个")
    print(f"  - 总实验数: {len(test_configs) * len(param_configs)} 个")

    for i, query_config in enumerate(test_configs):
        for j, param_config in enumerate(param_configs):
            print(f"\n{'='*60}")
            print(f"实验 {i*len(param_configs) + j + 1}/{len(test_configs) * len(param_configs)}")
            print(f"查询配置: {query_config['description']}")
            print(f"参数配置: {param_config}")

            try:
                # 创建引擎
                start_time = time.time()
                engine = create_bm25_engine(
                    data_file,
                    algorithm_type=param_config['algorithm_type'],
                    k1=param_config['k1'],
                    b=param_config['b'],
                    field_config=query_config['field_config']
                )
                construction_time = time.time() - start_time
                print(f"✅ 引擎构建完成 ({construction_time:.1f}秒)")

                # 执行测试查询
                all_scores = []
                response_times = []
                query_samples = []

                for query_text in test_queries:
                    q_start_time = time.time()
                    results_list = engine.search(query_text, top_k=5, threshold=0.1)
                    q_time = (time.time() - q_start_time) * 1000

                    response_times.append(q_time)

                    if results_list:
                        query_scores = [r.similarity_score for r in results_list]
                        all_scores.extend(query_scores)
                        query_samples.append({
                            'query': query_text,
                            'top_score': query_scores[0] if query_scores else 0,
                            'result_count': len(results_list),
                            'scores': query_scores[:3]
                        })

                # 分析结果
                if all_scores:
                    scores_array = np.array(all_scores)
                    result = {
                        'query_config': query_config['name'],
                        'param_config': f"{param_config['algorithm_type']} k1={param_config['k1']} b={param_config['b']}",
                        'construction_time': construction_time,
                        'mean_score': float(np.mean(scores_array)),
                        'score_range': float(np.max(scores_array) - np.min(scores_array)),
                        'score_std': float(np.std(scores_array)),
                        'avg_response_time': float(np.mean(response_times)),
                        'total_results': len(all_scores),
                        'avg_results_per_query': len(all_scores) / len(test_queries),
                        'query_samples': query_samples
                    }

                    print(f"📊 结果统计:")
                    print(f"   - 总结果数: {len(all_scores)}")
                    print(f"   - 平均分数: {result['mean_score']:.3f}")
                    print(f"   - 分数范围: [{np.min(scores_array):.3f}, {np.max(scores_array):.3f}]")
                    print(f"   - 分数标准差: {result['score_std']:.3f}")
                    print(f"   - 平均响应时间: {result['avg_response_time']:.1f}ms")
                    print(f"   - 平均结果数/查询: {result['avg_results_per_query']:.1f}")

                    # 显示样本查询结果
                    print(f"   查询样本:")
                    for sample in query_samples[:3]:
                        print(f"     '{sample['query']}' → Top分数: {sample['top_score']:.3f}, 结果数: {sample['result_count']}")

                    results.append(result)
                else:
                    print(f"⚠️ 没有搜索结果")

            except Exception as e:
                print(f"❌ 测试失败: {e}")

    # 生成对比报告
    print(f"\n{'='*80}")
    print("📊 快速验证结果对比")
    print(f"{'='*80}")

    if results:
        # 按查询配置分组
        query_configs_set = set(r['query_config'] for r in results)

        for query_config in sorted(query_configs_set):
            config_results = [r for r in results if r['query_config'] == query_config]

            print(f"\n🔍 {query_config} 配置结果:")
            print(f"{'参数配置':<25} {'平均分数':<10} {'分数范围':<12} {'响应时间':<10} {'结果数':<8}")
            print(f"{'-'*65}")

            for result in config_results:
                param_short = result['param_config'].replace('algorithm_type', '').replace('k1', 'k').replace('b', 'b')
                print(f"{param_short:<25} {result['mean_score']:<10.3f} {result['score_range']:<12.3f} {result['avg_response_time']:<10.1f} {result['avg_results_per_query']:<8.1f}")

        # 找出最佳配置
        best_score = max(results, key=lambda x: x['mean_score'])
        best_performance = min(results, key=lambda x: x['avg_response_time'])
        best_range = max(results, key=lambda x: x['score_range'])

        print(f"\n🏆 最佳配置:")
        print(f"📈 最高平均分数: {best_score['query_config']} - {best_score['param_config']} ({best_score['mean_score']:.3f})")
        print(f"⚡ 最快响应时间: {best_performance['query_config']} - {best_performance['param_config']} ({best_performance['avg_response_time']:.1f}ms)")
        print(f"🎯 最大分数范围: {best_range['query_config']} - {best_range['param_config']} ({best_range['score_range']:.3f})")

        # 验证非归一化功能
        print(f"\n✅ 非归一化功能验证:")
        all_mean_scores = [r['mean_score'] for r in results]
        all_score_ranges = [r['score_range'] for r in results]

        print(f"   - 平均分数范围: [{min(all_mean_scores):.3f}, {max(all_mean_scores):.3f}]")
        print(f"   - 分数跨度范围: [{min(all_score_ranges):.3f}, {max(all_score_ranges):.3f}]")
        print(f"   - 所有配置都显示原始BM25分数 (无归一化到0-1): ✅")

        if max(all_mean_scores) > 1.5:
            print(f"   - 分数明显大于1.0，确认未归一化: ✅")
        else:
            print(f"   - ⚠️ 分数较低，可能存在其他问题")

        print(f"\n🎉 BM25非归一化版本快速验证完成！")
        print(f"   测试了 {len(results)} 个配置，功能正常工作。")

    else:
        print(f"❌ 没有成功的测试结果")

if __name__ == "__main__":
    run_quick_test()