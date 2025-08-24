import torch
import torch as t
from torch import nn
import numpy as np
import scipy.sparse as sp
from sklearn.cluster import KMeans
import time

init = nn.init.xavier_uniform_
uniformInit = nn.init.uniform

class RegionalGFormer(nn.Module):
    """真正的区域注意力GFormer实现"""
    
    def __init__(self, num_users, num_items, embed_dim=64, num_regions=4, gcn_layers=2):
        super(RegionalGFormer, self).__init__()
        
        self.num_users = num_users
        self.num_items = num_items
        self.embed_dim = embed_dim
        self.num_regions = num_regions
        self.gcn_layers = gcn_layers
        
        # 嵌入层
        self.user_embeds = nn.Parameter(init(t.empty(num_users, embed_dim)))
        self.item_embeds = nn.Parameter(init(t.empty(num_items, embed_dim)))
        
        # GCN层
        self.gcn_layers_list = nn.ModuleList([GCNLayer() for _ in range(gcn_layers)])
        
        # 区域注意力层
        self.regional_attention = RegionalAttentionLayer(embed_dim, num_regions)
        
        # 预测层
        self.predictor = nn.Linear(embed_dim, 1)
        
        # 区域分配（初始化为None，训练时动态分配）
        self.user_regions = None
        self.item_regions = None
        
    def get_all_embeds(self):
        """获取所有节点的嵌入"""
        return t.cat([self.user_embeds, self.item_embeds], dim=0)
    
    def assign_regions(self, adj_matrix):
        """基于图结构为节点分配区域"""
        print("正在分配节点区域...")
        
        # 获取当前嵌入
        all_embeds = self.get_all_embeds().detach().cpu().numpy()
        
        # 使用K-means聚类分配区域
        kmeans = KMeans(n_clusters=self.num_regions, random_state=42, n_init=10)
        all_regions = kmeans.fit_predict(all_embeds)
        
        # 分离用户和物品的区域分配
        self.user_regions = t.tensor(all_regions[:self.num_users], dtype=t.long).cuda()
        self.item_regions = t.tensor(all_regions[self.num_users:], dtype=t.long).cuda()
        
        # 打印区域分布
        print("用户区域分布:", t.bincount(self.user_regions))
        print("物品区域分布:", t.bincount(self.item_regions))
        
    def forward(self, adj_matrix, user_ids=None, item_ids=None):
        """前向传播"""
        # 如果还没有分配区域，先分配
        if self.user_regions is None or self.item_regions is None:
            self.assign_regions(adj_matrix)
        
        # 获取初始嵌入
        all_embeds = self.get_all_embeds()
        embeds_list = [all_embeds]
        
        # GCN层传播
        for gcn_layer in self.gcn_layers_list:
            all_embeds = gcn_layer(adj_matrix, all_embeds)
            embeds_list.append(all_embeds)
        
        # 聚合所有层的嵌入
        final_embeds = sum(embeds_list)
        
        # 分离用户和物品嵌入
        user_embeds = final_embeds[:self.num_users]
        item_embeds = final_embeds[self.num_users:]
        
        # 应用区域注意力
        user_embeds = self.regional_attention(user_embeds, self.user_regions)
        item_embeds = self.regional_attention(item_embeds, self.item_regions)
        
        return user_embeds, item_embeds
    
    def predict(self, user_embeds, item_embeds):
        """预测用户-物品交互分数"""
        return t.sum(user_embeds * item_embeds, dim=-1)


class RegionalAttentionLayer(nn.Module):
    """真正的区域注意力层 - 只在区域内计算注意力"""
    
    def __init__(self, embed_dim, num_regions, num_heads=4):
        super(RegionalAttentionLayer, self).__init__()
        
        self.embed_dim = embed_dim
        self.num_regions = num_regions
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        assert embed_dim % num_heads == 0, "embed_dim必须能被num_heads整除"
        
        # 注意力变换矩阵
        self.q_transform = nn.Linear(embed_dim, embed_dim)
        self.k_transform = nn.Linear(embed_dim, embed_dim)
        self.v_transform = nn.Linear(embed_dim, embed_dim)
        
        # 输出投影
        self.output_proj = nn.Linear(embed_dim, embed_dim)
        
        # Dropout
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, embeds, region_assignments):
        """
        Args:
            embeds: [N, embed_dim] 节点嵌入
            region_assignments: [N] 每个节点的区域分配
        """
        batch_size, embed_dim = embeds.shape
        
        # 生成Q, K, V
        Q = self.q_transform(embeds).view(batch_size, self.num_heads, self.head_dim)
        K = self.k_transform(embeds).view(batch_size, self.num_heads, self.head_dim)
        V = self.v_transform(embeds).view(batch_size, self.num_heads, self.head_dim)
        
        # 初始化输出
        output = t.zeros_like(embeds)
        
        # 对每个区域分别计算注意力
        for region_id in range(self.num_regions):
            # 找到属于当前区域的节点
            region_mask = (region_assignments == region_id)
            region_indices = t.where(region_mask)[0]
            
            if len(region_indices) == 0:
                continue
                
            # 提取当前区域的Q, K, V
            region_Q = Q[region_indices]  # [region_size, num_heads, head_dim]
            region_K = K[region_indices]  # [region_size, num_heads, head_dim]
            region_V = V[region_indices]  # [region_size, num_heads, head_dim]
            
            # 计算区域内注意力分数
            # [region_size, num_heads, region_size]
            attention_scores = t.matmul(region_Q, region_K.transpose(-2, -1)) / np.sqrt(self.head_dim)
            
            # Softmax归一化
            attention_weights = t.softmax(attention_scores, dim=-1)
            attention_weights = self.dropout(attention_weights)
            
            # 应用注意力权重
            # [region_size, num_heads, head_dim]
            region_output = t.matmul(attention_weights, region_V)
            
            # 重塑并投影
            region_output = region_output.view(len(region_indices), embed_dim)
            region_output = self.output_proj(region_output)
            
            # 将结果放回对应位置
            output[region_indices] = region_output
        
        return output + embeds  # 残差连接


class GCNLayer(nn.Module):
    """图卷积层"""
    
    def __init__(self):
        super(GCNLayer, self).__init__()
        
    def forward(self, adj_matrix, embeds):
        """
        Args:
            adj_matrix: 稀疏邻接矩阵
            embeds: 节点嵌入
        """
        return t.spmm(adj_matrix, embeds)


class RegionalGFormerTrainer:
    """区域注意力GFormer训练器"""
    
    def __init__(self, model, learning_rate=0.001):
        self.model = model
        self.optimizer = t.optim.Adam(model.parameters(), lr=learning_rate)
        self.criterion = nn.BCEWithLogitsLoss()
        
    def train_epoch(self, adj_matrix, train_data, batch_size=1024):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        num_batches = 0
        
        # 随机打乱训练数据
        indices = t.randperm(len(train_data))
        
        for i in range(0, len(train_data), batch_size):
            batch_indices = indices[i:i+batch_size]
            batch_data = train_data[batch_indices]
            
            users = batch_data[:, 0].long()
            items = batch_data[:, 1].long()
            labels = batch_data[:, 2].float()
            
            # 前向传播
            user_embeds, item_embeds = self.model(adj_matrix)
            
            # 获取批次嵌入
            batch_user_embeds = user_embeds[users]
            batch_item_embeds = item_embeds[items]
            
            # 预测
            predictions = self.model.predict(batch_user_embeds, batch_item_embeds)
            
            # 计算损失
            loss = self.criterion(predictions, labels)
            
            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
        return total_loss / num_batches
    
    def evaluate(self, adj_matrix, test_data, k=10):
        """评估模型"""
        self.model.eval()
        
        with t.no_grad():
            user_embeds, item_embeds = self.model(adj_matrix)
            
            # 计算所有用户-物品对的分数
            all_scores = t.mm(user_embeds, item_embeds.t())
            
            recalls = []
            ndcgs = []
            
            for user_id in range(self.model.num_users):
                # 获取测试物品
                user_test_items = test_data[test_data[:, 0] == user_id][:, 1]
                if len(user_test_items) == 0:
                    continue
                
                # 获取推荐物品
                user_scores = all_scores[user_id]
                _, top_items = t.topk(user_scores, k)
                top_items = top_items.cpu().numpy()
                
                # 计算Recall@K
                hit_items = np.intersect1d(top_items, user_test_items.cpu().numpy())
                recall = len(hit_items) / len(user_test_items)
                recalls.append(recall)
                
                # 计算NDCG@K
                dcg = 0
                for i, item in enumerate(top_items):
                    if item in user_test_items:
                        dcg += 1 / np.log2(i + 2)
                
                idcg = sum([1 / np.log2(i + 2) for i in range(min(len(user_test_items), k))])
                ndcg = dcg / idcg if idcg > 0 else 0
                ndcgs.append(ndcg)
        
        return np.mean(recalls), np.mean(ndcgs)


def create_synthetic_data(num_users=1000, num_items=1000, num_interactions=10000):
    """创建合成数据用于测试"""
    print(f"创建合成数据: {num_users}用户, {num_items}物品, {num_interactions}交互")
    
    # 生成随机交互
    users = np.random.randint(0, num_users, num_interactions)
    items = np.random.randint(0, num_items, num_interactions)
    ratings = np.ones(num_interactions)  # 所有交互都是正样本
    
    # 创建邻接矩阵
    total_nodes = num_users + num_items
    adj_matrix = sp.coo_matrix((ratings, (users, items + num_users)), 
                              shape=(total_nodes, total_nodes))
    adj_matrix = adj_matrix + adj_matrix.T  # 对称化
    
    # 归一化
    rowsum = np.array(adj_matrix.sum(1))
    d_inv_sqrt = np.power(rowsum, -0.5).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    adj_matrix = d_mat_inv_sqrt.dot(adj_matrix).dot(d_mat_inv_sqrt)
    
    # 转换为PyTorch稀疏张量
    adj_matrix = adj_matrix.tocoo()
    indices = t.from_numpy(np.vstack((adj_matrix.row, adj_matrix.col))).long()
    values = t.from_numpy(adj_matrix.data).float()
    adj_tensor = t.sparse_coo_tensor(indices, values, adj_matrix.shape).cuda()
    
    # 创建训练和测试数据
    train_data = np.column_stack([users, items, ratings])
    
    # 生成负样本用于测试
    neg_users = np.random.randint(0, num_users, num_interactions // 2)
    neg_items = np.random.randint(0, num_items, num_interactions // 2)
    neg_ratings = np.zeros(num_interactions // 2)
    
    test_data = np.column_stack([neg_users, neg_items, neg_ratings])
    
    return adj_tensor, t.tensor(train_data).cuda(), t.tensor(test_data).cuda()


def main():
    """主函数 - 测试区域注意力GFormer"""
    print("=" * 60)
    print("区域注意力GFormer测试")
    print("=" * 60)
    
    # 参数设置
    num_users = 1000
    num_items = 1000
    embed_dim = 64
    num_regions = 6
    epochs = 10
    
    # 创建数据
    adj_matrix, train_data, test_data = create_synthetic_data(num_users, num_items)
    
    # 创建模型
    model = RegionalGFormer(
        num_users=num_users,
        num_items=num_items,
        embed_dim=embed_dim,
        num_regions=num_regions
    ).cuda()
    
    # 创建训练器
    trainer = RegionalGFormerTrainer(model)
    
    print(f"模型参数: {sum(p.numel() for p in model.parameters()):,}")
    print(f"训练数据: {len(train_data):,} 条")
    print(f"测试数据: {len(test_data):,} 条")
    print()
    
    # 训练模型
    print("开始训练...")
    for epoch in range(epochs):
        start_time = time.time()
        
        # 训练
        train_loss = trainer.train_epoch(adj_matrix, train_data)
        
        # 评估
        if epoch % 2 == 0:
            recall, ndcg = trainer.evaluate(adj_matrix, test_data)
            print(f"Epoch {epoch+1:2d}: Loss={train_loss:.4f}, "
                  f"Recall@10={recall:.4f}, NDCG@10={ndcg:.4f}, "
                  f"Time={time.time()-start_time:.2f}s")
        else:
            print(f"Epoch {epoch+1:2d}: Loss={train_loss:.4f}, "
                  f"Time={time.time()-start_time:.2f}s")
    
    print("\n训练完成!")
    
    # 最终评估
    print("\n最终评估:")
    recall, ndcg = trainer.evaluate(adj_matrix, test_data)
    print(f"Final Recall@10: {recall:.4f}")
    print(f"Final NDCG@10: {ndcg:.4f}")
    
    # 分析区域注意力效果
    print("\n区域注意力分析:")
    print(f"区域数量: {num_regions}")
    print(f"用户区域分布: {t.bincount(model.user_regions)}")
    print(f"物品区域分布: {t.bincount(model.item_regions)}")
    
    # 计算区域内注意力的计算复杂度
    user_region_sizes = t.bincount(model.user_regions).float()
    item_region_sizes = t.bincount(model.item_regions).float()
    
    # 理论复杂度分析
    total_complexity = t.sum(user_region_sizes ** 2) + t.sum(item_region_sizes ** 2)
    full_complexity = num_users ** 2 + num_items ** 2
    speedup_ratio = full_complexity / total_complexity
    
    print(f"理论计算复杂度降低: {speedup_ratio:.2f}x")
    print(f"平均区域大小: 用户={user_region_sizes.mean():.1f}, 物品={item_region_sizes.mean():.1f}")


if __name__ == "__main__":
    main()