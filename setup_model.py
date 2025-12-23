#!/usr/bin/env python3
"""
模型设置脚本

下载并配置 BAAI/bge-m3 模型用于语义查重。
支持使用镜像加速下载。
"""

import os
import sys
from pathlib import Path


def setup_hf_mirror():
    """设置 HuggingFace 镜像（国内加速）"""
    # 使用 hf-mirror.com 镜像
    os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
    print("已设置 HuggingFace 镜像: https://hf-mirror.com")


def download_model(model_name: str = 'BAAI/bge-m3', use_mirror: bool = True):
    """下载模型"""
    if use_mirror:
        setup_hf_mirror()

    print(f"\n开始下载模型: {model_name}")
    print("这可能需要几分钟到十几分钟，取决于网络速度...")
    print("-" * 50)

    try:
        from sentence_transformers import SentenceTransformer

        # 下载模型
        model = SentenceTransformer(model_name, trust_remote_code=True)

        # 测试模型
        print("\n测试模型...")
        test_embedding = model.encode(["这是一道数学题"])
        print(f"模型加载成功！向量维度: {test_embedding.shape[1]}")

        # 显示缓存位置
        cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
        print(f"\n模型已缓存到: {cache_dir}")

        return True

    except Exception as e:
        print(f"\n模型下载失败: {e}")
        return False


def check_dependencies():
    """检查依赖"""
    missing = []

    try:
        import sentence_transformers
        print(f"sentence-transformers: {sentence_transformers.__version__}")
    except ImportError:
        missing.append("sentence-transformers")

    try:
        import faiss
        print("faiss-cpu: 已安装")
    except ImportError:
        missing.append("faiss-cpu")

    try:
        import torch
        print(f"torch: {torch.__version__}")
    except ImportError:
        missing.append("torch")

    if missing:
        print(f"\n缺少依赖: {', '.join(missing)}")
        print("请运行: pip install " + " ".join(missing))
        return False

    return True


def main():
    print("=" * 60)
    print("语义查重模型设置工具")
    print("=" * 60)

    # 检查依赖
    print("\n[1/2] 检查依赖...")
    if not check_dependencies():
        print("\n请先安装依赖后再运行此脚本。")
        sys.exit(1)

    # 询问是否使用镜像
    use_mirror = True
    if len(sys.argv) > 1 and sys.argv[1] == '--no-mirror':
        use_mirror = False
        print("\n使用官方源下载（不使用镜像）")
    else:
        print("\n使用 hf-mirror.com 镜像加速下载")
        print("如需使用官方源，请运行: python setup_model.py --no-mirror")

    # 下载模型
    print("\n[2/2] 下载模型...")
    if download_model('BAAI/bge-m3', use_mirror=use_mirror):
        print("\n" + "=" * 60)
        print("设置完成！")
        print("=" * 60)
        print("\n现在可以运行查重脚本:")
        print("  python scripts/deduplication/run_semantic_deduplication.py")
    else:
        print("\n设置失败，请检查网络连接后重试。")
        sys.exit(1)


if __name__ == "__main__":
    main()
