#!/bin/bash

# 完整项目环境设置脚本
echo "🔧 题目查重工具环境设置"
echo "=========================="

# 检查Python版本
echo "📋 检查Python版本..."
python3 --version
if [ $? -ne 0 ]; then
    echo "❌ Python3 未安装，请先安装Python 3.9+"
    exit 1
fi

# 创建并激活虚拟环境
echo "📦 设置虚拟环境..."
./scripts/activate_env.sh

# 验证核心依赖
echo "🔍 验证核心依赖..."
python -c "import sentence_transformers; print('✅ Sentence Transformers:', sentence_transformers.__version__)"
python -c "import sympy; print('✅ SymPy:', sympy.__version__)"
python -c "import redis; print('✅ Redis:', redis.__version__)"
python -c "import rank_bm25; print('✅ rank_bm25 模块已安装')"

# 运行基础测试
echo "🧪 运行基础环境测试..."
python -c "print('✅ Python环境正常！')"

echo ""
echo "🎉 环境设置完成！"
echo ""
echo "📝 下一步："
echo "   1. 激活环境: source venv/bin/activate"
echo "   2. 运行快速测试: python scripts/bm25_quick_test.py --data data/processed/1_processed.json"
echo "   3. 查看脚本 -h 了解更多评测/报告选项"
echo ""
echo "🔧 开发命令："
echo "   - 运行测试: pytest"
echo "   - 代码格式化: black src/"
echo "   - 类型检查: mypy src/"
