# 使用Hugging Face镜像源加速模型下载

由于BAAI/bge-m3模型托管在Hugging Face Hub上，位于海外服务器，直接下载速度可能很慢。为了解决这个问题，我们提供了使用国内镜像源的选项。

## 设置Hugging Face镜像源

### 方法一：环境变量设置（推荐）

在运行脚本前，设置环境变量：

```bash
# 使用hf-mirror.com镜像源
export HF_MIRROR=https://hf-mirror.com
export HF_ENDPOINT=https://hf-mirror.com

# 解决PyTorch 2.6加载问题
export TORCH_LOAD_WEIGHTS_ONLY=False

# 然后运行查重脚本
python scripts/deduplication/run_semantic_deduplication.py
```

或者使用一行命令：

```bash
HF_MIRROR=https://hf-mirror.com HF_ENDPOINT=https://hf-mirror.com TORCH_LOAD_WEIGHTS_ONLY=False python scripts/deduplication/run_semantic_deduplication.py
```

### 方法二：永久设置

将以下内容添加到你的shell配置文件（如 `.bashrc`、`.zshrc`）中：

```bash
export HF_MIRROR=https://hf-mirror.com
export HF_ENDPOINT=https://hf-mirror.com
export TORCH_LOAD_WEIGHTS_ONLY=False
export SAFETENSORS_FAST_GPU=1
```

然后重新加载配置文件：

```bash
source ~/.zshrc  # 或 source ~/.bashrc
```

## 其他可用的镜像源

- https://hf-mirror.com
- https://huggingface.sukaka.top
- https://huggingface.co (官方源，可能较慢)

## 验证设置

如果镜像源设置成功，在加载模型时你会看到类似下面的输出：

```
使用Hugging Face镜像源: https://hf-mirror.com
加载模型: BAAI/bge-m3
```

## 解决PyTorch 2.6加载问题

由于PyTorch 2.6中`torch.load`的`weights_only`参数默认值从`False`改为`True`，可能会导致模型加载失败。我们已经通过代码更新自动设置了`TORCH_LOAD_WEIGHTS_ONLY=False`环境变量，但你也可以手动设置。

## 手动下载模型

如果仍然遇到下载问题，可以尝试手动下载模型：

1. 访问模型页面: https://huggingface.co/BAAI/bge-m3
2. 登录Hugging Face账户
3. 使用`huggingface-cli`下载:

```bash
huggingface-cli download BAAI/bge-m3 --local-dir ./models/bge-m3
```

然后修改代码以使用本地模型路径。

## 注意事项

1. 镜像源同步可能存在延迟，如果遇到问题可以尝试切换到官方源
2. 某些镜像源可能需要注册或登录才能使用
3. 如果模型已经下载过，后续运行将直接使用本地缓存，无需再次下载
4. 由于PyTorch 2.6的更新，我们添加了环境变量设置来解决模型加载问题