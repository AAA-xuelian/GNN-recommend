import pickle
import numpy as np
import torch
from scipy.sparse import csr_matrix, coo_matrix, dok_matrix
from Params import args
import scipy.sparse as sp
from Utils.TimeLogger import log
import torch as t
import torch.utils.data as data
import torch.utils.data as dataloader
import networkx as nx


class DataHandler:
    def __init__(self):
        # 检查CUDA是否可用，如果不可用则使用CPU
        if torch.cuda.is_available():
            self.device = "cuda:"+str(args.gpu)
        else:
            self.device = "cpu"
        if args.data == 'yelp':
            predir = './AdaGCL/Datasets/sparse_yelp/'
        elif args.data == 'ifashion':
            predir = '../Datasets/ifashion/'
        elif args.data == 'lastfm':
            predir = '../Datasets/lastfm/'
        self.predir = predir
        self.trnfile = predir + 'trnMat.pkl'
        self.tstfile = predir + 'tstMat.pkl'

    def single_source_shortest_path_length_range(self, graph, node_range, cutoff):  # 最短路径算法
        dists_dict = {}
        for node in node_range:
            dists_dict[node] = nx.single_source_shortest_path_length(graph, node, cutoff=None)
        return dists_dict

    def get_random_anchorset(self):
        n = self.num_nodes
        annchorset_id = np.random.choice(n, size=args.anchor_set_num, replace=False)
        graph = nx.Graph()
        graph.add_nodes_from(np.arange(args.user + args.item))

        rows = self.allOneAdj._indices()[0, :]
        cols = self.allOneAdj._indices()[1, :]

        rows = np.array(rows.cpu())
        cols = np.array(cols.cpu())

        edge_pair = list(zip(rows, cols))
        graph.add_edges_from(edge_pair)
        dists_array = np.zeros((len(annchorset_id), self.num_nodes))

        dicts_dict = self.single_source_shortest_path_length_range(graph, annchorset_id, None)
        for i, node_i in enumerate(annchorset_id):
            shortest_dist = dicts_dict[node_i]
            for j, node_j in enumerate(graph.nodes()):
                dist = shortest_dist.get(node_j, -1)
                if dist != -1:
                    dists_array[i, j] = 1 / (dist + 1)
        self.dists_array = dists_array
        self.anchorset_id = annchorset_id #

    def preSelect_anchor_set(self):
        self.num_nodes = args.user + args.item
        self.get_random_anchorset()

    def loadOneFile(self, filename):
        with open(filename, 'rb') as fs:
            ret = (pickle.load(fs) != 0).astype(np.float32)
        if type(ret) != coo_matrix:
            ret = sp.coo_matrix(ret)
        return ret

    def normalizeAdj(self, mat):
        degree = np.array(mat.sum(axis=-1))
        dInvSqrt = np.reshape(np.power(degree, -0.5), [-1])
        dInvSqrt[np.isinf(dInvSqrt)] = 0.0
        dInvSqrtMat = sp.diags(dInvSqrt)
        return mat.dot(dInvSqrtMat).transpose().dot(dInvSqrtMat).tocoo()

    def makeTorchAdj(self, trainMat):

        a = sp.csr_matrix((args.user, args.user))
        b = sp.csr_matrix((args.item, args.item))
        mat = sp.vstack([sp.hstack([a, trainMat]), sp.hstack([trainMat.transpose(), b])])
        mat = (mat != 0) * 1.0
        mat = (mat + sp.eye(mat.shape[0])) * 1.0
        mat = self.normalizeAdj(mat)

        # make cuda tensor
        idxs = t.from_numpy(np.vstack([mat.row, mat.col]).astype(np.int64))
        vals = t.from_numpy(mat.data.astype(np.float32))
        shape = t.Size(mat.shape)
        return t.sparse.FloatTensor(idxs, vals, shape).cuda()

    def makeAllOne(self, torchAdj):
        idxs = torchAdj._indices()
        vals = t.ones_like(torchAdj._values())
        shape = torchAdj.shape
        return t.sparse.FloatTensor(idxs, vals, shape).cuda()

    def LoadData(self):
        trnMat = self.loadOneFile(self.trnfile)
        tstMat = self.loadOneFile(self.tstfile)
        
        # 数据采样逻辑
        if args.sample_ratio < 1.0:
            print(f"对数据进行采样，采样比例: {args.sample_ratio}")
            trnMat, tstMat = self.sampleData(trnMat, tstMat, args.sample_ratio)
        
        args.user, args.item = trnMat.shape

        self.torchBiAdj = self.makeTorchAdj(trnMat)
        self.allOneAdj = self.makeAllOne(self.torchBiAdj)
        trnData = TrnData(trnMat)
        self.trnLoader = dataloader.DataLoader(trnData, batch_size=args.batch, shuffle=True, num_workers=0)
        tstData = TstData(tstMat, trnMat)
        self.tstLoader = dataloader.DataLoader(tstData, batch_size=args.tstBat, shuffle=False, num_workers=0)
    
    def sampleData(self, trnMat, tstMat, sample_ratio):
        """对数据进行采样"""
        import random
        random.seed(args.seed)
        np.random.seed(args.seed)
        
        n_users, n_items = trnMat.shape
        
        # 随机选择用户子集
        n_sample_users = int(n_users * sample_ratio)
        selected_users = np.random.choice(n_users, n_sample_users, replace=False)
        selected_users = np.sort(selected_users)
        
        # 从选中的用户交互中获取物品
        trn_coo = trnMat.tocoo()
        user_mask = np.isin(trn_coo.row, selected_users)
        selected_items = np.unique(trn_coo.col[user_mask])
        
        # 如果物品数量太少，随机添加一些物品
        min_items = min(int(n_items * sample_ratio), len(selected_items) * 2)
        if len(selected_items) < min_items:
            additional_items = np.random.choice(
                np.setdiff1d(np.arange(n_items), selected_items),
                min(min_items - len(selected_items), n_items - len(selected_items)),
                replace=False
            )
            selected_items = np.concatenate([selected_items, additional_items])
        
        selected_items = np.sort(selected_items)
        
        print(f"采样后规模: {len(selected_users)} 用户, {len(selected_items)} 物品")
        
        # 创建映射
        user_map = {old_id: new_id for new_id, old_id in enumerate(selected_users)}
        item_map = {old_id: new_id for new_id, old_id in enumerate(selected_items)}
        
        def sample_matrix(mat):
            coo = mat.tocoo()
            mask = np.isin(coo.row, selected_users) & np.isin(coo.col, selected_items)
            
            if mask.sum() == 0:
                return coo_matrix((len(selected_users), len(selected_items)))
            
            new_rows = np.array([user_map[old_row] for old_row in coo.row[mask]])
            new_cols = np.array([item_map[old_col] for old_col in coo.col[mask]])
            new_data = coo.data[mask]
            
            return coo_matrix((new_data, (new_rows, new_cols)), 
                            shape=(len(selected_users), len(selected_items)))
        
        sampled_trn = sample_matrix(trnMat)
        sampled_tst = sample_matrix(tstMat)
        
        print(f"采样后交互数 - 训练: {sampled_trn.nnz}, 测试: {sampled_tst.nnz}")
        
        return sampled_trn, sampled_tst


class TrnData(data.Dataset):
    def __init__(self, coomat):
        self.rows = coomat.row
        self.cols = coomat.col
        self.dokmat = coomat.todok()
        self.negs = np.zeros(len(self.rows)).astype(np.int32)

    def negSampling(self):
        for i in range(len(self.rows)):
            u = self.rows[i]
            while True:
                iNeg = np.random.randint(args.item)
                if (u, iNeg) not in self.dokmat:
                    break
            self.negs[i] = iNeg

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        return self.rows[idx], self.cols[idx], self.negs[idx]


class TstData(data.Dataset):
    def __init__(self, coomat, trnMat):
        self.csrmat = (trnMat.tocsr() != 0) * 1.0

        tstLocs = [None] * coomat.shape[0]
        tstUsrs = set()
        for i in range(len(coomat.data)):
            row = coomat.row[i]
            col = coomat.col[i]
            if tstLocs[row] is None:
                tstLocs[row] = list()
            tstLocs[row].append(col)
            tstUsrs.add(row)
        tstUsrs = np.array(list(tstUsrs))
        self.tstUsrs = tstUsrs
        self.tstLocs = tstLocs

    def __len__(self):
        return len(self.tstUsrs)

    def __getitem__(self, idx):
        return self.tstUsrs[idx], np.reshape(self.csrmat[self.tstUsrs[idx]].toarray(), [-1])
