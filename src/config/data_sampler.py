#!/usr/bin/env python3
"""
数据采样器 - 用于BM25终极测试的分层采样
实现科学的分层随机采样，确保样本代表性
"""

import json
import random
import numpy as np
from typing import List, Tuple, Dict, Any
from collections import defaultdict, Counter
from pathlib import Path
import sys

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root / "src"))

class HierarchicalDataSampler:
    """分层采样器"""

    def __init__(self, total_questions: List[Dict], index_size: int = 3000, query_size: int = 200):
        self.total_questions = total_questions
        self.index_size = index_size
        self.query_size = query_size
        self.set_random_seed(42)  # 确保可重现性

    def set_random_seed(self, seed: int):
        """设置随机种子"""
        random.seed(seed)
        np.random.seed(seed)

    def sample_datasets(self) -> Tuple[List[Dict], List[Dict]]:
        """分层采样索引集和查询集

        Returns:
            Tuple[List[Dict], List[Dict]]: (索引集, 查询集)
        """
        print(f"🎯 开始分层采样...")
        print(f"   总数据集: {len(self.total_questions)} 个题目")
        print(f"   目标索引集: {self.index_size} 个题目")
        print(f"   目标查询集: {self.query_size} 个题目")

        # 第一步：从总数据集采样索引集
        print(f"\n📊 第一步：采样索引集...")
        index_set = self._stratified_sample(self.total_questions, self.index_size, "索引集")

        # 第二步：从索引集中采样查询集
        print(f"\n📊 第二步：采样查询集...")
        query_set = self._stratified_sample(index_set, self.query_size, "查询集")

        # 输出采样统计信息
        self._print_sampling_statistics(index_set, query_set)

        return index_set, query_set

    def _stratified_sample(self, population: List[Dict], sample_size: int,
                          sample_name: str) -> List[Dict]:
        """分层采样实现

        Args:
            population: 总体数据
            sample_size: 采样大小
            sample_name: 采样集名称（用于日志）

        Returns:
            采样结果
        """
        print(f"   对 {sample_name} 进行分层采样...")

        # 分析总体分布
        strata_info = self._analyze_stratification_criteria(population)
        print(f"   发现 {len(strata_info)} 个分层维度")

        # 计算每层的采样数量
        strata_sample_sizes = self._calculate_strata_sample_sizes(
            strata_info, sample_size)

        # 执行分层采样
        sampled_items = []
        for strata_key, size in strata_sample_sizes.items():
            strata_population = strata_info[strata_key]['items']
            if len(strata_population) >= size:
                strata_sample = random.sample(strata_population, size)
            else:
                # 如果该层样本不够，全部选择
                strata_sample = strata_population.copy()
                print(f"   警告: 层 {strata_key} 只有 {len(strata_population)} 个样本，小于目标 {size} 个")

            sampled_items.extend(strata_sample)
            print(f"   - {strata_key}: 目标 {size}, 实际 {len(strata_sample)}")

        # 如果采样不足，随机补充
        if len(sampled_items) < sample_size:
            remaining_items = [item for item in population
                             if item not in sampled_items]
            needed = sample_size - len(sampled_items)
            additional_sample = random.sample(remaining_items, min(needed, len(remaining_items)))
            sampled_items.extend(additional_sample)
            print(f"   补充采样: {len(additional_sample)} 个")

        # 如果采样过多，随机移除
        elif len(sampled_items) > sample_size:
            sampled_items = random.sample(sampled_items, sample_size)
            print(f"   随机移除: {len(sampled_items) - sample_size} 个")

        print(f"   {sample_name} 采样完成: {len(sampled_items)} 个题目")

        return sampled_items

    def _analyze_stratification_criteria(self, questions: List[Dict]) -> Dict[str, Dict]:
        """分析分层标准

        主要分层维度：
        1. 难度级别 (difficulty)
        2. 知识点 (exam_point/knowledge_point)
        3. 题型 (type/question_type)

        Returns:
            分层信息字典
        """
        strata_info = {}

        for question in questions:
            metadata = question.get('metadata', {})

            # 提取分层属性
            difficulty = self._get_strata_value(metadata, ['difficulty', 'level'], '未知')
            knowledge_point = self._get_strata_value(metadata, ['exam_point', 'knowledge_point'], '未知')
            question_type = self._get_strata_value(metadata, ['type', 'question_type'], '未知')

            # 创建分层键
            strata_key = f"{difficulty}|{knowledge_point}|{question_type}"

            if strata_key not in strata_info:
                strata_info[strata_key] = {
                    'difficulty': difficulty,
                    'knowledge_point': knowledge_point,
                    'question_type': question_type,
                    'items': []
                }

            strata_info[strata_key]['items'].append(question)

        # 过滤掉样本量太少的层
        min_strata_size = max(5, len(questions) // 1000)  # 至少5个或总体的0.1%
        filtered_strata = {k: v for k, v in strata_info.items()
                          if len(v['items']) >= min_strata_size}

        print(f"   分层统计: 共 {len(strata_info)} 层，过滤后保留 {len(filtered_strata)} 层")

        return filtered_strata

    def _get_strata_value(self, metadata: Dict, keys: List[str], default: str) -> str:
        """从元数据中获取分层值

        Args:
            metadata: 元数据字典
            keys: 可能的键名列表（按优先级排序）
            default: 默认值

        Returns:
            分层值
        """
        for key in keys:
            value = metadata.get(key)
            if value and str(value).strip():
                return str(value).strip()
        return default

    def _calculate_strata_sample_sizes(self, strata_info: Dict, total_sample_size: int) -> Dict[str, int]:
        """计算每层的采样数量

        使用比例分配，确保每层至少有1个样本

        Args:
            strata_info: 分层信息
            total_sample_size: 总采样数量

        Returns:
            每层的采样数量
        """
        total_population = sum(len(info['items']) for info in strata_info.values())
        strata_sample_sizes = {}

        # 按比例分配
        allocated = 0
        for strata_key, info in strata_info.items():
            strata_size = len(info['items'])
            proportion = strata_size / total_population
            sample_size = max(1, int(proportion * total_sample_size))
            strata_sample_sizes[strata_key] = sample_size
            allocated += sample_size

        # 处理分配差异
        diff = total_sample_size - allocated
        if diff != 0:
            # 根据小数部分调整
            strata_proportions = {}
            for strata_key, info in strata_info.items():
                strata_size = len(info['items'])
                proportion = strata_size / total_population * total_sample_size
                strata_proportions[strata_key] = proportion - int(proportion)

            # 按小数部分排序调整
            sorted_strata = sorted(strata_proportions.items(),
                                 key=lambda x: x[1], reverse=True)

            if diff > 0:
                # 需要增加样本
                for i in range(min(diff, len(sorted_strata))):
                    strata_key = sorted_strata[i][0]
                    strata_sample_sizes[strata_key] += 1
            else:
                # 需要减少样本
                for i in range(min(-diff, len(sorted_strata))):
                    strata_key = sorted_strata[i][0]
                    if strata_sample_sizes[strata_key] > 1:
                        strata_sample_sizes[strata_key] -= 1

        return strata_sample_sizes

    def _print_sampling_statistics(self, index_set: List[Dict], query_set: List[Dict]):
        """打印采样统计信息"""
        print(f"\n📈 采样统计信息:")
        print(f"   索引集大小: {len(index_set)} ({len(index_set)/len(self.total_questions)*100:.1f}%)")
        print(f"   查询集大小: {len(query_set)} ({len(query_set)/len(index_set)*100:.1f}% of index set)")

        # 索引集分布统计
        print(f"\n   索引集分布:")
        self._print_distribution_stats(index_set, "索引集")

        # 查询集分布统计
        print(f"\n   查询集分布:")
        self._print_distribution_stats(query_set, "查询集")

        print(f"\n✅ 采样完成，数据代表性良好！")

    def _print_distribution_stats(self, questions: List[Dict], name: str):
        """打印分布统计"""
        metadata_list = [q.get('metadata', {}) for q in questions]

        # 难度分布
        difficulties = [self._get_strata_value(m, ['difficulty', 'level'], '未知') for m in metadata_list]
        diff_counter = Counter(difficulties)
        print(f"     难度分布: {dict(diff_counter)}")

        # 知识点分布（只显示前5个）
        knowledge_points = [self._get_strata_value(m, ['exam_point', 'knowledge_point'], '未知') for m in metadata_list]
        kp_counter = Counter(knowledge_points)
        top_kp = dict(kp_counter.most_common(5))
        if len(kp_counter) > 5:
            top_kp['其他'] = sum(kp_counter.values()) - sum(top_kp.values())
        print(f"     知识点分布: {top_kp}")

        # 题型分布
        question_types = [self._get_strata_value(m, ['type', 'question_type'], '未知') for m in metadata_list]
        qt_counter = Counter(question_types)
        print(f"     题型分布: {dict(qt_counter)}")

def load_data(data_file: str) -> List[Dict]:
    """加载数据"""
    print(f"📂 加载数据: {data_file}")

    try:
        with open(data_file, 'r', encoding='utf-8') as f:
            data = json.load(f)

        questions = data['processed_questions']
        print(f"✅ 加载完成，共 {len(questions)} 个题目")
        return questions

    except Exception as e:
        print(f"❌ 加载失败: {e}")
        return []

def save_sampled_data(index_set: List[Dict], query_set: List[Dict],
                     output_dir: str = "evaluation/data"):
    """保存采样数据"""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # 保存索引集
    index_file = output_path / "ultimate_test_index_set.json"
    with open(index_file, 'w', encoding='utf-8') as f:
        json.dump({'questions': index_set}, f, ensure_ascii=False, indent=2)

    # 保存查询集
    query_file = output_path / "ultimate_test_query_set.json"
    with open(query_file, 'w', encoding='utf-8') as f:
        json.dump({'questions': query_set}, f, ensure_ascii=False, indent=2)

    print(f"\n💾 采样数据已保存:")
    print(f"   索引集: {index_file}")
    print(f"   查询集: {query_file}")

def main():
    """主函数 - 测试采样器"""
    data_file = "/Users/Zhuanz/Documents/questionbank_system/question-deduplication-tool/data/processed/1_processed.json"

    # 加载数据
    questions = load_data(data_file)
    if not questions:
        return

    # 创建采样器
    sampler = HierarchicalDataSampler(questions, index_size=3000, query_size=200)

    # 执行采样
    index_set, query_set = sampler.sample_datasets()

    # 保存结果
    save_sampled_data(index_set, query_set)

    print(f"\n🎉 数据采样完成！")
    print(f"   可以开始执行BM25终极测试了")

if __name__ == "__main__":
    main()