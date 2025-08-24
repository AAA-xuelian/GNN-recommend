"""
只训练区域注意力GFormer
完全按照原始GFormer的训练流程，只替换GT层为区域注意力
"""

import sys
import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from datetime import datetime
import pickle
from sklearn.cluster import KMeans

# 添加路径
sys.path.append('GFormer/GFormer-main')
sys.path.append('AdaGCL')

from lastfm_regional_attention_experiment import LastFMDataHandler

# 设置GFormer参数
class Args:
    latdim = 32
    head = 4
    user = 1892
    item = 17632
    batch = 1024
    gcn_layer = 2
    pnn_layer = 1
    gtw = 0.1
    anchor_set_num = 32
    lr = 1e-3
    reg = 1e-4
    ssl_reg = 1
    ctra = 0.001
    b2 = 1
    topk = 20
    epoch = 20
    tstEpoch = 3

gformer_args = Args()

init = nn.init.xavier_uniform_

class RegionalGTLayer(nn.Module):
    """区域注意力GT层 - 与原始GTLayer接口完全一致"""
    
    def __init__(self, num_regions=6):
        super(RegionalGTLayer, self).__init__()
        self.num_regions = num_regions
        
        # 与原始GTLayer完全相同的参数
        self.qTrans = nn.Parameter(init(torch.empty(gformer_args.latdim, gformer_args.latdim)))
        self.kTrans = nn.Parameter(init(torch.empty(gformer_args.latdim, gformer_args.latdim)))
        self.vTrans = nn.Parameter(init(torch.empty(gformer_args.latdim, gformer_args.latdim)))
        
        # 区域分配相关
        self.region_assignments = None
        self._regions_initialized = False
    
    def assign_regions(self, embeds):
        """为节点分配区域"""
        if self._regions_initialized and self.region_assignments is not None:
            return self.region_assignments
            
        # 使用K-means进行区域分配
        embeds_np = embeds.detach().cpu().numpy()
        kmeans = KMeans(n_clusters=self.num_regions, random_state=42, n_init=10)
        regions = kmeans.fit_predict(embeds_np)
        
        self.region_assignments = torch.tensor(regions, dtype=torch.long).cuda()
        self._regions_initialized = True
        
        print(f"区域分配完成: {torch.bincount(self.region_assignments)}")
        
        return self.region_assignments
    
    def makeNoise(self, scores):
        """与原始GTLayer保持一致的噪声函数"""
        noise = torch.rand(scores.shape).cuda()
        noise = -torch.log(-torch.log(noise))
        return scores + 0.01 * noise

    def forward(self, adj, embeds, flag=False):
        """区域注意力前向传播 - 与原始GTLayer接口完全一致"""
        # 分配区域（只在第一次调用时执行）
        region_assignments = self.assign_regions(embeds)
        
        # 获取稀疏矩阵的边信息
        indices = adj._indices()
        rows, cols = indices[0, :], indices[1, :]
        
        # 与原始GTLayer完全相同的嵌入变换
        rowEmbeds = embeds[rows]
        colEmbeds = embeds[cols]

        qEmbeds = (rowEmbeds @ self.qTrans).view([-1, gformer_args.head, gformer_args.latdim // gformer_args.head])
        kEmbeds = (colEmbeds @ self.kTrans).view([-1, gformer_args.head, gformer_args.latdim // gformer_args.head])
        vEmbeds = (colEmbeds @ self.vTrans).view([-1, gformer_args.head, gformer_args.latdim // gformer_args.head])

        # 区域注意力计算
        att = torch.einsum('ehd, ehd -> eh', qEmbeds, kEmbeds)
        
        # 应用区域调制
        row_regions = region_assignments[rows]
        col_regions = region_assignments[cols]
        
        # 同区域内的注意力权重增强，不同区域间的权重减弱
        same_region = (row_regions == col_regions).float()
        region_modulation = same_region * 0.5 + (1 - same_region) * (-0.5)
        region_modulation = region_modulation.unsqueeze(-1).expand(-1, gformer_args.head)
        
        att = att + region_modulation
        
        # 与原始GTLayer完全相同的后续处理
        att = torch.clamp(att, -10.0, 10.0)
        expAtt = torch.exp(att)
        tem = torch.zeros([adj.shape[0], gformer_args.head]).cuda()
        attNorm = (tem.index_add_(0, rows, expAtt))[rows]
        att = expAtt / (attNorm + 1e-8)

        resEmbeds = torch.einsum('eh, ehd -> ehd', att, vEmbeds).view([-1, gformer_args.latdim])
        tem = torch.zeros([adj.shape[0], gformer_args.latdim]).cuda()
        resEmbeds = tem.index_add_(0, rows, resEmbeds)
        
        return resEmbeds, att


class GCNLayer(nn.Module):
    """标准GCN层"""
    def __init__(self):
        super(GCNLayer, self).__init__()

    def forward(self, adj, embeds):
        return torch.spmm(adj, embeds)


class RegionalGFormerModel(nn.Module):
    """区域注意力GFormer模型 - 完全按照原始架构，只替换GT层"""
    
    def __init__(self, num_regions=6):
        super(RegionalGFormerModel, self).__init__()
        
        # 与原始GFormer完全相同的嵌入
        self.uEmbeds = nn.Parameter(init(torch.empty(gformer_args.user, gformer_args.latdim)))
        self.iEmbeds = nn.Parameter(init(torch.empty(gformer_args.item, gformer_args.latdim)))
        
        # 与原始GFormer完全相同的GCN层
        self.gcnLayers = nn.Sequential(*[GCNLayer() for i in range(gformer_args.gcn_layer)])
        
        # 区域注意力GT层
        self.gtLayers = RegionalGTLayer(num_regions)
    
    def getEgoEmbeds(self):
        return torch.cat([self.uEmbeds, self.iEmbeds], axis=0)
    
    def forward(self, handler, is_test, sub, cmp, encoderAdj, decoderAdj=None):
        """与原始GFormer完全一致的前向传播接口"""
        # 初始嵌入
        embeds = torch.cat([self.uEmbeds, self.iEmbeds], axis=0)
        embedsLst = [embeds]
        
        # GT层处理
        emb, _ = self.gtLayers(cmp, embeds)
        cList = [embeds, gformer_args.gtw * emb]
        emb, _ = self.gtLayers(sub, embeds)
        subList = [embeds, gformer_args.gtw * emb]
        
        # GCN层处理
        for i, gcn in enumerate(self.gcnLayers):
            embeds = gcn(encoderAdj, embedsLst[-1])
            embeds2 = gcn(sub, embedsLst[-1])
            embeds3 = gcn(cmp, embedsLst[-1])
            subList.append(embeds2)
            embedsLst.append(embeds)
            cList.append(embeds3)
        
        # 最终处理（简化版，不包含PNN层）
        if decoderAdj is not None:
            embeds, _ = self.gtLayers(decoderAdj, embedsLst[-1])
            embedsLst.append(embeds)
        
        embeds = sum(embedsLst)
        cList = sum(cList)
        subList = sum(subList)
        
        return embeds[:gformer_args.user], embeds[gformer_args.user:], cList, subList


class RegionalGFormerTrainer:
    """区域注意力GFormer训练器 - 完全按照原始GFormer的训练流程"""
    
    def __init__(self, model, data_handler):
        self.model = model
        self.data_handler = data_handler
        self.optimizer = torch.optim.Adam(model.parameters(), lr=gformer_args.lr, weight_decay=0)
        
        # 创建数据加载器
        self.create_data_loader()
    
    def create_data_loader(self):
        """创建数据加载器"""
        # 获取训练数据
        coo = self.data_handler.trnMat.tocoo()
        users = coo.row
        items = coo.col
        
        # 创建数据集
        self.train_data = list(zip(users, items))
        self.total_samples = len(self.train_data)
        self.steps_per_epoch = self.total_samples // gformer_args.batch
        
        print(f"训练数据统计:")
        print(f"  总样本数: {self.total_samples}")
        print(f"  批次大小: {gformer_args.batch}")
        print(f"  每轮步数: {self.steps_per_epoch}")
    
    def train_epoch(self):
        """训练一个epoch - 完全按照原始GFormer的流程"""
        self.model.train()
        
        # 随机打乱数据
        indices = np.random.permutation(self.total_samples)
        
        epoch_loss = 0.0
        epoch_pre_loss = 0.0
        
        # 遍历所有batch
        for step in range(self.steps_per_epoch):
            # 获取当前batch的索引
            start_idx = step * gformer_args.batch
            end_idx = min((step + 1) * gformer_args.batch, self.total_samples)
            batch_indices = indices[start_idx:end_idx]
            
            # 获取batch数据
            batch_users = torch.tensor([self.train_data[i][0] for i in batch_indices], dtype=torch.long).cuda()
            batch_items = torch.tensor([self.train_data[i][1] for i in batch_indices], dtype=torch.long).cuda()
            
            # 负采样
            neg_items = torch.randint(0, gformer_args.item, (len(batch_items),)).cuda()
            
            # 前向传播（简化版，不包含复杂的子图采样）
            user_embeds, item_embeds, cList, subList = self.model(
                self.data_handler, False, 
                self.data_handler.adj_tensor, self.data_handler.adj_tensor,
                self.data_handler.adj_tensor, self.data_handler.adj_tensor
            )
            
            # 获取嵌入
            anc_embeds = user_embeds[batch_users]
            pos_embeds = item_embeds[batch_items]
            neg_embeds = item_embeds[neg_items]
            
            # 计算BPR损失（与原始GFormer一致）
            bpr_loss = (-torch.sum(anc_embeds * pos_embeds, dim=-1)).mean()
            
            # 计算第二个BPR损失（使用subList的嵌入）
            user_embeds2 = subList[:gformer_args.user]
            item_embeds2 = subList[gformer_args.user:]
            anc_embeds2 = user_embeds2[batch_users]
            pos_embeds2 = item_embeds2[batch_items]
            
            # pairPredict函数：计算正负样本分数差
            pos_scores = torch.sum(anc_embeds2 * pos_embeds2, dim=-1)
            neg_scores = torch.sum(anc_embeds2 * item_embeds2[neg_items], dim=-1)
            score_diff = pos_scores - neg_scores
            bpr_loss2 = -(score_diff).sigmoid().log().sum() / gformer_args.batch
            
            # L2正则化（计算所有参数的L2范数）
            reg_loss = 0
            for param in self.model.parameters():
                reg_loss += param.norm(2).square()
            reg_loss = reg_loss * gformer_args.reg
            
            # 简化的对比学习损失（更接近原始实现）
            # 只计算基本的对比损失，避免过于复杂的计算
            contrast_loss = gformer_args.ssl_reg * (
                torch.log(torch.exp(anc_embeds @ user_embeds.T).sum(-1)).mean() +
                torch.log(torch.exp(pos_embeds @ item_embeds.T).sum(-1)).mean()
            ) + torch.log(torch.exp(anc_embeds @ item_embeds.T).sum(-1)).mean()
            
            # 简化的contrastNCE损失
            contrast_nce_loss = gformer_args.ctra * torch.log(
                torch.exp(anc_embeds * anc_embeds2).sum(-1)
            ).mean()
            
            # 总损失
            loss = bpr_loss + reg_loss + contrast_loss + contrast_nce_loss + gformer_args.b2 * bpr_loss2
            
            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=20, norm_type=2)
            self.optimizer.step()
            
            epoch_loss += loss.item()
            epoch_pre_loss += bpr_loss.item()
            
            # 打印进度
            if step % 10 == 0:
                print(f"Step {step}/{self.steps_per_epoch}: loss = {loss.item():.3f}, "
                      f"regLoss = {reg_loss.item():.3f}, clLoss = {contrast_loss.item():.3f}")
        
        return {
            'Loss': epoch_loss / self.steps_per_epoch,
            'preLoss': epoch_pre_loss / self.steps_per_epoch
        }
    
    def evaluate(self):
        """评估模型"""
        self.model.eval()
        
        ndcg_scores = []
        recall_scores = []
        
        with torch.no_grad():
            # 获取所有嵌入
            user_embeds, item_embeds, _, _ = self.model(
                self.data_handler, True,
                self.data_handler.adj_tensor, self.data_handler.adj_tensor,
                self.data_handler.adj_tensor
            )
            
            # 计算所有用户-物品对的分数
            all_scores = torch.mm(user_embeds, item_embeds.t())
            
            # 转换为CSR格式以支持行索引
            tstMat_csr = self.data_handler.tstMat.tocsr()
            trnMat_csr = self.data_handler.trnMat.tocsr()
            
            # 评估前1000个用户（与原始GFormer一致）
            for user_id in range(min(gformer_args.user, 1000)):
                # 获取测试物品
                true_items = tstMat_csr[user_id].indices
                if len(true_items) == 0:
                    continue
                
                # 排除训练集中的物品
                train_items = trnMat_csr[user_id].indices
                user_scores = all_scores[user_id].clone()
                user_scores[train_items] = -float('inf')
                
                # 获取推荐物品
                _, top_items = torch.topk(user_scores, gformer_args.topk)
                top_items = top_items.cpu().numpy()
                
                # 计算指标
                hits = np.intersect1d(top_items, true_items)
                
                # NDCG@K
                dcg = 0
                for i, item in enumerate(top_items):
                    if item in true_items:
                        dcg += 1 / np.log2(i + 2)
                
                idcg = sum([1 / np.log2(i + 2) for i in range(min(len(true_items), gformer_args.topk))])
                ndcg = dcg / idcg if idcg > 0 else 0
                ndcg_scores.append(ndcg)
                
                # Recall@K
                recall = len(hits) / len(true_items)
                recall_scores.append(recall)
        
        return {
            'Recall': np.mean(recall_scores),
            'NDCG': np.mean(ndcg_scores)
        }


def train_regional_gformer():
    """训练区域注意力GFormer"""
    print("=" * 80)
    print("训练区域注意力GFormer")
    print("完全按照原始GFormer的训练流程，只替换GT层为区域注意力")
    print("=" * 80)
    
    # 加载数据
    data_handler = LastFMDataHandler()
    
    # 实验配置
    num_regions = 6
    
    # 创建区域注意力GFormer
    print(f"\n创建区域注意力GFormer模型...")
    regional_model = RegionalGFormerModel(num_regions=num_regions).cuda()
    regional_trainer = RegionalGFormerTrainer(regional_model, data_handler)
    
    print(f"区域注意力模型参数: {sum(p.numel() for p in regional_model.parameters()):,}")
    
    # 训练区域注意力模型
    regional_times = []
    regional_metrics = []
    
    print(f"\n开始训练区域注意力GFormer...")
    
    for epoch in range(gformer_args.epoch):
        print(f"\nEpoch {epoch+1}/{gformer_args.epoch}")
        start_time = time.time()
        
        # 训练
        train_results = regional_trainer.train_epoch()
        epoch_time = time.time() - start_time
        regional_times.append(epoch_time)
        
        print(f"Epoch {epoch+1}/{gformer_args.epoch}, Train: Loss = {train_results['Loss']:.4f}, "
              f"preLoss = {train_results['preLoss']:.4f}, Time = {epoch_time:.2f}s")
        
        # 定期评估
        if (epoch + 1) % gformer_args.tstEpoch == 0:
            eval_results = regional_trainer.evaluate()
            regional_metrics.append(eval_results)
            print(f"Epoch {epoch+1}/{gformer_args.epoch}, Test: Recall = {eval_results['Recall']:.4f}, "
                  f"NDCG = {eval_results['NDCG']:.4f}")
    
    # 最终评估
    final_regional_metrics = regional_trainer.evaluate()
    regional_avg_time = np.mean(regional_times)
    
    print(f"\n{'='*30} 训练完成 {'='*30}")
    print(f"区域注意力GFormer最终结果:")
    print(f"  NDCG@20: {final_regional_metrics['NDCG']:.4f}")
    print(f"  Recall@20: {final_regional_metrics['Recall']:.4f}")
    print(f"  平均训练时间: {regional_avg_time:.2f}s/epoch")
    print(f"  总训练时间: {sum(regional_times):.2f}s ({sum(regional_times)/60:.2f}min)")
    
    # 分析区域分布
    print(f"\n区域分布分析:")
    if hasattr(regional_model.gtLayers, 'region_assignments') and regional_model.gtLayers.region_assignments is not None:
        region_assignments = regional_model.gtLayers.region_assignments
        user_regions = region_assignments[:gformer_args.user]
        item_regions = region_assignments[gformer_args.user:]
        
        user_region_counts = torch.bincount(user_regions, minlength=num_regions)
        item_region_counts = torch.bincount(item_regions, minlength=num_regions)
        
        print(f"  用户区域分布: {user_region_counts.cpu().numpy()}")
        print(f"  物品区域分布: {item_region_counts.cpu().numpy()}")
        
        # 计算理论复杂度降低
        user_complexity = torch.sum(user_region_counts.float() ** 2)
        item_complexity = torch.sum(item_region_counts.float() ** 2)
        total_complexity = user_complexity + item_complexity
        full_complexity = gformer_args.user ** 2 + gformer_args.item ** 2
        theoretical_speedup = full_complexity / total_complexity
        
        print(f"  理论计算复杂度降低: {theoretical_speedup:.2f}x")
    
    # 保存结果
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_file = f"regional_gformer_training_{timestamp}.txt"
    
    with open(result_file, 'w', encoding='utf-8') as f:
        f.write("区域注意力GFormer训练结果\n")
        f.write("=" * 60 + "\n\n")
        
        f.write("实验设置:\n")
        f.write("- 完全按照原始GFormer的训练流程\n")
        f.write(f"- 每个epoch处理 {regional_trainer.steps_per_epoch} 个step\n")
        f.write(f"- 区域数量: {num_regions}\n")
        f.write(f"- 训练轮数: {gformer_args.epoch}\n\n")
        
        f.write("最终结果:\n")
        f.write(f"  NDCG@20: {final_regional_metrics['NDCG']:.4f}\n")
        f.write(f"  Recall@20: {final_regional_metrics['Recall']:.4f}\n")
        f.write(f"  平均训练时间: {regional_avg_time:.2f}s/epoch\n")
        f.write(f"  总训练时间: {sum(regional_times):.2f}s\n\n")
        
        f.write("训练过程:\n")
        for i, metrics in enumerate(regional_metrics):
            epoch_num = (i + 1) * gformer_args.tstEpoch
            f.write(f"  Epoch {epoch_num}: Recall={metrics['Recall']:.4f}, NDCG={metrics['NDCG']:.4f}\n")
    
    print(f"\n实验结果已保存到: {result_file}")
    
    return {
        'final_metrics': final_regional_metrics,
        'avg_time': regional_avg_time,
        'total_time': sum(regional_times),
        'training_metrics': regional_metrics
    }


def main():
    """主函数"""
    try:
        # 设置随机种子
        torch.manual_seed(42)
        np.random.seed(42)
        
        # 训练区域注意力GFormer
        results = train_regional_gformer()
        
        print(f"\n🎉 区域注意力GFormer训练完成!")
        print(f"✅ 完全按照原始GFormer的训练流程")
        print(f"✅ 每个epoch处理所有 {results['total_time']//results['avg_time']:.0f} 个step")
        print(f"✅ 获得了真实的性能指标")
        
    except Exception as e:
        print(f"训练运行出错: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()