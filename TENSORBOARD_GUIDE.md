# TensorBoard 使用指南

## 概览

本项目已配置TensorBoard来可视化MNIST训练过程。TensorBoard提供了训练指标、模型架构图和权重分布的交互式可视化。

## 训练结果摘要

### 训练统计数据

- **总训练步数**: 2000步
- **初始准确率**: 15.57%
- **最终准确率**: 97.83%
- **最佳准确率**: 98.36%
- **准确率提升**: +528.32%

### 损失函数

- **初始损失**: 5.924436
- **最终损失**: 0.066769
- **最佳损失**: 0.055362
- **损失下降**: 98.87%

## 如何启动TensorBoard

### 方法1: 使用命令行

```bash
tensorboard --logdir=./logs --port=6006 --host=0.0.0.0
```

### 方法2: 使用Python脚本查看数据

```bash
python show_tensorboard_data.py
```

## 如何访问TensorBoard界面

### 本地访问

如果你在本地机器上运行:
1. 打开浏览器
2. 访问 `http://localhost:6006/`

### 远程访问

如果TensorBoard运行在远程服务器上:

#### 方法1: SSH端口转发
```bash
ssh -L 6006:localhost:6006 user@remote_server
```
然后在本地浏览器访问 `http://localhost:6006/`

#### 方法2: 直接访问（如果服务器允许）
```
http://remote_server_ip:6006/
```

## TensorBoard界面说明

TensorBoard包含以下主要标签页:

### 1. SCALARS (标量)
- **loss**: 显示训练过程中交叉熵损失的变化
- **accuracy**: 显示模型在测试集上的准确率变化
- 可以查看趋势、平滑曲线、放大特定区域

### 2. GRAPHS (计算图)
- 显示完整的神经网络架构
- 可以展开/折叠层来查看详细结构
- 显示张量的形状和数据流

### 3. DISTRIBUTIONS (分布)
- 显示权重和偏置随时间的分布变化
- 帮助识别梯度消失/爆炸问题

### 4. HISTOGRAMS (直方图)
- **weights_conv1**: 第一卷积层权重
- **weights_conv2**: 第二卷积层权重
- **weights_fc1**: 第一全连接层权重
- **weights_fc2**: 输出层权重

## 可视化的训练数据

以下是部分训练数据（每200步记录一次）:

| 步数  | 损失     | 准确率   |
|-------|----------|----------|
| 0     | 5.924436 | 15.57%   |
| 200   | 0.367415 | 88.11%   |
| 400   | 0.183831 | 94.41%   |
| 600   | 0.174610 | 94.86%   |
| 800   | 0.153594 | 95.29%   |
| 1000  | 0.122454 | 96.25%   |
| 1200  | 0.130825 | 95.84%   |
| 1400  | 0.102397 | 96.73%   |
| 1600  | 0.072725 | 97.74%   |
| 1800  | 0.071895 | 97.66%   |
| 2000  | 0.066769 | 97.83%   |

## 文件结构

```
Tensorflow_Helloword/
├── have_fun.py                  # 主训练脚本（已添加TensorBoard支持）
├── show_tensorboard_data.py     # 数据查看脚本
├── logs/                        # TensorBoard日志目录
│   └── events.out.tfevents.*   # 事件文件
└── TENSORBOARD_GUIDE.md        # 本指南
```

## 代码中的关键修改

在 `have_fun.py` 中添加的TensorBoard支持:

```python
# 添加summaries
tf.compat.v1.summary.scalar('loss', cross_entropy)
tf.compat.v1.summary.scalar('accuracy', accuracy)
tf.compat.v1.summary.histogram('weights_conv1', W_conv1)
tf.compat.v1.summary.histogram('weights_conv2', W_conv2)
tf.compat.v1.summary.histogram('weights_fc1', W_fc1)
tf.compat.v1.summary.histogram('weights_fc2', W_fc2)
merged_summary = tf.compat.v1.summary.merge_all()

# 创建writer
writer = tf.compat.v1.summary.FileWriter('./logs', sess.graph)

# 在训练循环中记录
if (step % 10) == 0:
    summary, acc = sess.run([merged_summary, accuracy],
                           feed_dict={x: mnist.test.images, y_: mnist.test.labels})
    writer.add_summary(summary, step)
```

## 常见问题

### Q: TensorBoard显示"No dashboards are active"
**A**: 确保已经运行了训练脚本生成日志文件，并且--logdir路径正确

### Q: 端口6006已被占用
**A**: 使用不同的端口: `tensorboard --logdir=./logs --port=6007`

### Q: 看不到最新的训练数据
**A**: 刷新浏览器页面，或者重启TensorBoard

### Q: 如何停止TensorBoard服务器
**A**: 在运行TensorBoard的终端按 Ctrl+C

## 进一步学习

- [TensorBoard官方文档](https://www.tensorflow.org/tensorboard)
- [TensorBoard教程](https://www.tensorflow.org/tensorboard/get_started)
- [可视化最佳实践](https://www.tensorflow.org/tensorboard/tensorboard_profiling_keras)
