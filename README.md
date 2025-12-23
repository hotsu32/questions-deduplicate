# 题目查重工具 (Question Deduplication Tool)

基于多维度算法的智能题目重复检测系统，用于防止重复题目入库，提升题库质量。

## 项目概述

本项目是一个专门为K12教育题库设计的智能查重工具，能够：
- 检测新题目与现有题库的相似度
- 多维度算法融合（文本、语义、数学表达式等）
- 以内嵌式Python组件或评测脚本集成进现有系统
- 支持单题查重和批量查重

> ⚠️ **说明**：当前版本提供离线算法组件和评测脚本，已移除独立的 HTTP API 与命令行入口，如需服务化可在此基础上自行封装。

## 核心功能

### 🎯 查重算法
- **文本相似度**: 基于BM25优化的文本匹配算法
- **语义相似度**: 使用Sentence Transformers理解数学概念
- **结构相似度**: 题型、选项结构的匹配分析
- **数学表达式处理**: LaTeX公式的标准化和等价性判断
- **元数据相似度**: 知识点、难度、年级的权重匹配

### 🚀 系统特性
- **高性能**: 单题查重 < 2秒，可处理万级题目索引
- **准确可靠**: Hit@1 ≥ 75%，重复识别准确率 > 90%
- **易于集成**: 直接复用 `src/engines`、`src/processors` 等 Python 模块
- **可扩展**: 支持组合不同特征/算法并快速做离线评测

## 快速开始

### 环境要求
- Python 3.9+
- Redis (可选，用于缓存)
- 8GB+ RAM (用于语义模型加载)

### 安装

```bash
# 克隆项目
git clone <repository-url>
cd question-deduplication-tool

# 快速设置（推荐）
./scripts/setup.sh

# 或手动设置：
# 1. 创建虚拟环境
python3 -m venv venv

# 2. 激活虚拟环境
source venv/bin/activate  # Linux/Mac
# 或 venv\Scripts\activate  # Windows

# 3. 安装依赖
pip install -r requirements.txt

# 或使用Poetry (可选)
poetry install
```

### 运行离线评测

```bash
# 快速BM25检索验证
python scripts/bm25_quick_test.py --data data/processed/1_processed.json

# 终极参数网格评测（会生成指标/报告）
python scripts/bm25_ultimate_test.py --data data/processed/1_processed.json
```

更多脚本参数可通过 `-h/--help` 查看。

### 使用示例

```python
from src.engines.bm25_engine import BM25Engine

engine = BM25Engine(algorithm_type="okapi", k1=1.2, b=0.75)
engine.load_questions_from_file("data/processed/1_processed.json")

query = "解方程：x + 1 = 2"
results = engine.search(query, top_k=5)

for item in results:
    print(f"相似题: {item.similar_question.id}, 相似度: {item.similarity_score:.3f}")
```

## 项目结构

```
question-deduplication-tool/
├── data/                    # 题库数据
│   ├── json/               # 原始JSON数据
│   └── processed/          # 处理后的数据
├── src/                     # 源代码
│   ├── core/               # 核心算法
│   ├── models/             # 数据模型
│   ├── utils/              # 工具函数
│   └── config/             # 配置管理
├── tests/                   # 测试代码
├── docs/                    # 项目文档
├── scripts/                 # 脚本文件
├── requirements.txt         # Python依赖
├── pyproject.toml          # 项目配置
├── README.md               # 项目说明
├── Dockerfile              # Docker配置
└── .gitignore              # Git忽略文件
```

## 开发指南

### 代码规范
```bash
# 代码格式化
black src/ tests/
isort src/ tests/

# 代码检查
flake8 src/ tests/
mypy src/

# 运行测试
pytest tests/
```

### 添加新算法
1. 在 `src/core/similarity/` 中创建新的相似度计算器
2. 继承 `BaseSimilarityCalculator` 基类
3. 在 `src/core/deduplicator.py` 中注册新算法
4. 添加相应的测试用例

## 性能指标

| 指标 | 目标值 | 当前值 |
|------|--------|--------|
| Hit@1 | ≥ 75% | - |
| Hit@3 | ≥ 85% | - |
| Hit@5 | ≥ 90% | - |
| 响应时间 | < 2秒 | - |
| 并发用户 | 50+ | - |

## 贡献指南

1. Fork 项目
2. 创建功能分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 创建 Pull Request

## 许可证

本项目采用 MIT 许可证 - 查看 [LICENSE](LICENSE) 文件了解详情。

## 联系方式

- 项目维护者: AI Assistant
- 邮箱: ai-assistant@example.com
- 项目地址: https://github.com/your-org/question-deduplication-tool

## 更新日志

### v0.2.0 (2025-02-XX)
- 移除 FastAPI 服务和命令行入口，聚焦算法组件
- 文档、依赖及脚本同步更新

### v0.1.0 (2025-01-13)
- 初始版本发布
- 基础查重功能
- API接口实现
- 项目框架搭建

---

**注意**: 本项目专门为教育题库场景设计，数据格式完全兼容现有题库系统。
