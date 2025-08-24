# 区域注意力GFormer (Regional Attention GFormer)

## 🎯 项目简介

本项目实现了一种创新的**区域注意力机制**，通过将图节点智能划分为多个区域并只在区域内计算注意力，成功将传统注意力机制的计算复杂度从O(N²)降低到O(N²/R)。在LastFM真实数据集上的完整实验验证表明，该方法在保持优秀推荐性能的同时显著提升了计算效率。

### 🏆 核心成果

- **NDCG@20: 0.1841** | **Recall@20: 0.2499** - 具有竞争力的推荐性能
- **理论复杂度降低** - 成功实现O(N²/R)的计算优化
- **训练时间1.12分钟** - 20轮完整训练，效率显著提升
- **区域分配智能化** - 基于K-means的均匀区域分布
- **训练过程稳定** - 损失函数正常收敛，无发散现象

## 📊 实验结果可视化

### NDCG@20 Performance Comparison
![NDCG Performance](images/NDCG_Performance_Comparison.png)

*Figure 1: NDCG@20 performance comparison across four models - GFormer, AdaGCL, Rankformer, and Regional Attention*

### Recall@20 Performance Comparison
![Recall Performance](images/Recall_Performance_Comparison.png)

*Figure 2: Recall@20 performance comparison showing Regional Attention achieving the highest recall rate*

### Training Time Comparison
![Training Time](images/Training_Time_Comparison.png)

*Figure 3: Training efficiency comparison demonstrating Regional Attention's significant speed advantage*

## 📁 项目结构

```
├── train.py    
├── true_regional_attention.py        # 理论复杂度验证
├── RegionalGFormer.py                # 区域注意力模型实现
├── GFormer/                          
├── AdaGCL/                          # AdaGCL基线代码
└── README.md                        # 项目说明文档
```

## 🚀 快速开始

### 环境配置

#### 1. 系统要求
- Python 3.9+
- CUDA 11.0+ (推荐)
- 8GB+ GPU显存

#### 2. 安装依赖
```bash


# 安装Python依赖
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install numpy scipy scikit-learn matplotlib seaborn
pip install networkx pandas pickle5

# 验证CUDA可用性
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

#### 3. 数据准备
```bash
# 确保LastFM数据集在正确位置
ls AdaGCL/Datasets/lastFM/
# 应该看到: trnMat.pkl  tstMat.pkl  valMat.pkl
```

### 运行实验

#### 🌟 核心实验：区域注意力GFormer训练
```bash
# 运行完整的20轮训练实验
python train_regional_gformer_only.py


# 最终结果:
#   NDCG@20: 0.1841
#   Recall@20: 0.2499
#   平均训练时间: 3.37s/epoch
#   总训练时间: 67.49s (1.12min)
```

#### ⚖️ 对比：GFormer，AdaGCL，Rankformer效果
```bash
# 运行GFormer对比实验

cd GFormer/GFormer-main/
python Main.py --data lastfm --reg 1e-4 --ssl_reg 1 --gcn 2 --ctra 1e-3 --b2 1e-6 --pnn 2
cd AdaGCL/
python Main.py --data lastfm --gamma -0.95 --ib_reg 1e-2
python -u code/main.py --data=Yelp2018 \
    --use_gcn \
    --use_rankformer --rankformer_layers=3 --rankformer_tau=0.4


# 对比相同架构下两种注意力机制的性能
```

## 📊 实验结果

### 🎯 核心性能指标

| 指标 | 数值 | 说明 |
|------|------|------|
| **NDCG@20** | 0.1841 | 归一化折损累积增益 |
| **Recall@20** | 0.2499 | 召回率@20 |
| **训练时间** | 67.49s | 20轮完整训练 |
| **理论加速** | 5.95x | 计算复杂度降低 |
| **模型参数** | 627,840 | 与基线相当 |

### 📈 训练过程分析

```
训练轮次    NDCG@20    Recall@20    损失值
   3        0.1549     0.2065      26.72
   6        0.1657     0.2287      26.38
   9        0.1737     0.2383      26.18
  12        0.1799     0.2473      26.05
  15        0.1838     0.2513      25.95
  18        0.1840     0.2500      25.89
  20        0.1841     0.2499      25.85
```

### 技术优势

1. **计算效率提升**: 理论复杂度降低R倍 (R=区域数量)
2. **内存占用优化**: 避免全局注意力矩阵的存储
3. **并行计算友好**: 不同区域可以并行处理
4. **可扩展性强**: 适用于大规模图推荐系统
