import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
import warnings
from utils.timefeatures import time_features
from utils.inverterfeatures import inverter_features
from utils.preddate import generate_pred_dates
from data_provider.growatt_merge import merge_meteo_influx
from data_provider.huawei_merge import  merge_influx_and_meteo
from data_provider.merge_pgsql_meteo import merge_pgsql_and_meteo
from data_provider.huawei_influx_inv import fetch_influx_data

warnings.filterwarnings('ignore')

# Dataset_SolarInverter 古瑞瓦特-历史-(逆变器+气象）-训练测试
# Dataset_SolarStation 华为-历史-(数采+逆变器)-训练测试

# Dataset_Pred 古瑞瓦特-历史-(逆变器+气象）-预测推理
# Dataset_Influx_Meteo_Pred 古瑞瓦特-实时-(逆变器+气象)-预测推理
# Dataset_InvSta_Pred 华为-实时-(数采+逆变器)-预测推理
# Dataset2_Growatt 古瑞瓦特-历史-(数采+气象)

class Dataset2_Growatt(Dataset):
    def __init__(self, root_path, flag='train', size=None, data_path='test1.csv', freq='t', scalers=None, station_id = None):
        # size [seq_len, label_len, pred_len]
        # info
        if size == None:
            self.seq_len = 24 * 4
            self.label_len = 24 * 2
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]

        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.freq = freq
        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        self.feat_scaler = StandardScaler()
        self.target_scaler = StandardScaler()

        file_path = os.path.join(self.root_path, self.data_path)
        df_raw = pd.read_csv(file_path)

        num_train = int(len(df_raw) * 0.7)
        num_valid = int(len(df_raw) * 0.1)
        num_test = int(len(df_raw) * 0.2)
        border1s = [0, num_train - self.seq_len, len(df_raw) - num_test - self.seq_len]
        border2s = [num_train, num_train + num_valid, len(df_raw)]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        '''
            df_raw.columns:  ['date', ...(other features), target feature]
        '''

        feature_cols = list(df_raw.columns[1:-1])  # 其余特征
        target_col = df_raw.columns[-1]  # 最后一列 = 目标
        train_feature_data= df_raw[feature_cols][border1s[0]:border2s[0]]
        train_target_data = df_raw[[target_col]][border1s[0]:border2s[0]]

        # === 2.1 归一化其它特征 ===
        self.feat_scaler.fit(train_feature_data.values)
        data_features = self.feat_scaler.transform(df_raw[feature_cols].values)

        # === 2.2 归一化目标列 ===
        self.target_scaler.fit(train_target_data.values)
        data_target = self.target_scaler.transform(df_raw[[target_col]].values)

        data = np.concatenate([data_features, data_target], axis=1)  # 拼接

        # 把字符串时间格式 → 转换为 datetime 对象
        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)

        data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
        data_stamp = data_stamp.transpose(1, 0) # (n_features, len(dates)) -> (len(dates), n_features)

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.data_stamp = data_stamp

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        return self.target_scaler.inverse_transform(data)

class Dataset_Solar_GroupInverter(Dataset):
    def __init__(self, root_path, flag='train', size=None, data_path='test1.csv', freq='t', scalers=None):
        # size [seq_len, label_len, pred_len]
        # info
        if size == None:
            self.seq_len = 24 * 4
            self.label_len = 24 * 2
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]

        # init
        assert flag in ['train', 'test', 'val']
        self.set_type = flag

        self.freq = freq
        self.root_path = root_path
        self.data_path = data_path

        self.feat_scaler = StandardScaler()
        self.target_scaler = StandardScaler()

        self.time_col = 'date'
        self.group_col = 'inverter_code'

        self.index_map = []  # 索引表：[(inv_id, start_idx), ...]
        self.cache = {}  # cache[inv_id][split] = {'X': np.array, 'y': np.array, 'stamp': np.array} 保证属性存在

        self.__read_data__()

    def __read_data__(self):
        file_path = os.path.join(self.root_path, self.data_path)
        df_raw = pd.read_csv(file_path)

        '''
            df_raw.columns:  ['date', 'inverter_code'...(other features), target feature]
        '''
        feature_cols = list(df_raw.columns[2:-1])  # 其它输入特征
        target_col = df_raw.columns[-1]  # 目标列（最后一列）
        #df_raw[self.time_col] = pd.to_datetime(df_raw[self.time_col])

        # 先做一次“仅训练分片”的收集，用于 fit 标准化器
        train_feat_blocks = []
        train_tgt_blocks = []

        # 先建立空 cache,保证重置缓存
        self.cache = {}

        # 逐逆变器分组，时间划分
        for inv_id, g in df_raw.groupby(self.group_col):
            g = g.sort_values(self.time_col).reset_index(drop=True)
            n = len(g)
            n_train = int(n * 0.7)
            n_val = int(n * 0.1)
            # test 自动吃掉剩余
            idx_train = slice(0, n_train)
            idx_val = slice(n_train - self.seq_len, n_train + n_val)
            idx_test = slice(n_train + n_val - self.seq_len, n)

            splits = {
                'train': g.iloc[idx_train].copy(),
                'val': g.iloc[idx_val].copy(),
                'test': g.iloc[idx_test].copy(),
            }

            # 收集训练分片的原始特征/目标用于 scaler 拟合（避免泄漏）
            train_feat_blocks.append(splits['train'][feature_cols].values)
            train_tgt_blocks.append(splits['train'][[target_col]].values)

            # 把分片先放入 cache 的占位（稍后归一化后再替换为 numpy）
            self.cache[inv_id] = {
                'train': splits['train'],
                'val': splits['val'],
                'test': splits['test'],
            }

        # === 归一化器在所有训练分片上 fit ===
        if len(train_feat_blocks) > 0:
            feat_train_all = np.vstack(train_feat_blocks)
            tgt_train_all = np.vstack(train_tgt_blocks)
            self.feat_scaler.fit(feat_train_all)
            self.target_scaler.fit(tgt_train_all)

        # === 归一化 + 构造 X/y/stamp 并建立样本起点索引 ===
        need = self.seq_len + self.pred_len  # 保证 r_end = s_end + pred_len 不越界
        self.index_map = []

        new_cache = {}
        for inv_id, splits in self.cache.items():
            new_cache[inv_id] = {}
            for split_name, part in splits.items():
                if len(part) == 0:
                    # 空分片（很短的逆变器数据也许会出现）
                    new_cache[inv_id][split_name] = {'X': np.empty((0, 0)), 'y': np.empty((0, 1)),
                                                     'stamp': np.empty((0, 0))}
                    continue

                # --- 逆变器嵌入特征（保持你原有逻辑） ---
                inv_feat = inverter_features(part[self.group_col])  # (N, dim_inv)

                # --- 其它输入特征 ---
                feat_mat = self.feat_scaler.transform(part[feature_cols].values)  # (N, d_feat)

                # --- 目标特征 ---
                tgt_mat = self.target_scaler.transform(part[[target_col]].values)  # (N, 1)

                # --- 组装 data（与原版保持一致：X/Y 都含 inv + feat + tgt） ---
                data = np.concatenate([inv_feat, feat_mat, tgt_mat], axis=1)  # (N, d_inv + d_feat + 1)

                # --- 时间特征（mark）---
                data_stamp = time_features(pd.to_datetime(part[self.time_col].values), freq=self.freq)  # (n_mark, N)
                data_stamp = data_stamp.transpose(1, 0)  # (N, n_mark)

                new_cache[inv_id][split_name] = {
                    'X': data, 'y': data, 'stamp': data_stamp
                }

                # --- 为当前 split 建立样本起点索引（只为当前 flag 的分片建立） ---
                if split_name == self.set_type:
                    L = len(part)
                    # 允许起点范围 [0, L - need]，这样 s_end = s + seq_len，且 s_end + pred_len <= L
                    for s in range(0, max(0, L - need) + 1):
                        self.index_map.append((inv_id, s))

        self.cache = new_cache  # 用归一化后的缓存替换

    # --------- Dataset 接口 ----------
    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, index):
        inv_id, s = self.index_map[index]
        buf = self.cache[inv_id][self.set_type]

        X = buf['X']  # (L, d_x)
        Y = buf['y']  # (L, d_y)  —— 与 X 同通道；若上面改成 tgt_mat，这里就是 (L,1)
        mark = buf['stamp']  # (L, d_mark)

        s_begin = s
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len  # = s_end + self.pred_len

        seq_x = X[s_begin:s_end]
        seq_y = Y[r_begin:r_end]
        seq_x_mark = mark[s_begin:s_end]
        seq_y_mark = mark[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    # 仅对“目标列”的反归一化（保持与原版一致的接口）
    def inverse_transform(self, data):
        return self.target_scaler.inverse_transform(data)

    def get_scaler(self):
        return self.feat_scaler, self.target_scaler

class Dataset_SolarInverter(Dataset):
    def __init__(self, root_path, flag='train', size=None, data_path='test1.csv', freq='t', scalers=None,
                 station_id = None):
        # size [seq_len, label_len, pred_len]
        # info
        if size == None:
            self.seq_len = 24 * 4
            self.label_len = 24 * 2
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]

        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.station_id = station_id
        self.freq = freq
        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        self.feat_scaler = StandardScaler()
        self.target_scaler = StandardScaler()

        file_path = os.path.join(self.root_path, self.data_path)
        df_raw = pd.read_csv(file_path)
        #print(df_raw.head())

        num_train = int(len(df_raw) * 0.7)
        num_valid = int(len(df_raw) * 0.1)
        num_test = int(len(df_raw) * 0.2)
        border1s = [0, num_train - self.seq_len, len(df_raw) - num_test - self.seq_len]
        border2s = [num_train, num_train + num_valid, len(df_raw)]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        '''
            df_raw.columns:  ['date', 'inverter_code'...(other features), target feature]
        '''

        feature_cols = list(df_raw.columns[2:-1])  # 其余特征
        target_col = df_raw.columns[-1]  # 最后一列 = 目标
        train_feature_data= df_raw[feature_cols][border1s[0]:border2s[0]]
        train_target_data = df_raw[[target_col]][border1s[0]:border2s[0]]

        # === 2.1 归一化其它特征 ===
        self.feat_scaler.fit(train_feature_data.values)
        data_features = self.feat_scaler.transform(df_raw[feature_cols].values)

        # === 2.2 归一化目标列 ===
        self.target_scaler.fit(train_target_data.values)
        data_target = self.target_scaler.transform(df_raw[[target_col]].values)

        # 拼接归一化后的逆变器列和其他列：dataframe --> numpy ndarray
        data_inverter = inverter_features(df_raw['inverter_code'], self.station_id)
        data = np.concatenate([data_inverter, data_features, data_target], axis=1)  # 拼接

        # 把字符串时间格式 → 转换为 datetime 对象
        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)

        data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
        data_stamp = data_stamp.transpose(1, 0) # (n_features, len(dates)) -> (len(dates), n_features)

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.data_stamp = data_stamp

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        return self.target_scaler.inverse_transform(data)

class Dataset_SolarStation(Dataset):
    # 拿去做光伏数采和多个逆变器发电量的训练，特别注意：更改了参数列却没有调回来就去训练别的数据集了
    def __init__(self, root_path, flag='train', size=None, data_path='test1.csv', freq='t', scalers=None):
        # size [seq_len, label_len, pred_len]
        # info
        if size == None:
            self.seq_len = 24 * 4
            self.label_len = 24 * 2
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]

        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.freq = freq
        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        self.feat_scaler = StandardScaler()
        self.target_scaler = StandardScaler()

        file_path = os.path.join(self.root_path, self.data_path)
        df_raw = pd.read_csv(file_path)
        #print(df_raw.head())

        num_train = int(len(df_raw) * 0.7)
        num_valid = int(len(df_raw) * 0.1)
        num_test = int(len(df_raw) * 0.2)
        border1s = [0, num_train - self.seq_len, len(df_raw) - num_test - self.seq_len]
        border2s = [num_train, num_train + num_valid, len(df_raw)]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        '''
            df_raw.columns:  ['date', ...(other features), target feature]
        '''

        feature_cols = list(df_raw.columns[1:-1])  # 其余特征
        target_col = df_raw.columns[-1]  # 最后一列 = 目标
        train_feature_data= df_raw[feature_cols][border1s[0]:border2s[0]]
        train_target_data = df_raw[[target_col]][border1s[0]:border2s[0]]

        # === 2.1 归一化其它特征 ===
        self.feat_scaler.fit(train_feature_data.values)
        data_features = self.feat_scaler.transform(df_raw[feature_cols].values)

        # === 2.2 归一化目标列 ===
        self.target_scaler.fit(train_target_data.values)
        data_target = self.target_scaler.transform(df_raw[[target_col]].values)

        # 拼接归一化后的逆变器列和其他列：dataframe --> numpy ndarray
        data = np.concatenate([data_features, data_target], axis=1)  # 拼接

        # 把字符串时间格式 → 转换为 datetime 对象
        df_raw["date"] = pd.to_datetime(df_raw["date"])
        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)

        data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
        data_stamp = data_stamp.transpose(1, 0) # (n_features, len(dates)) -> (len(dates), n_features)

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.data_stamp = data_stamp

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        return self.target_scaler.inverse_transform(data)

class Dataset_Pred(Dataset):
    def __init__(self, root_path, flag='pred', size=None, data_path='test1.csv',
                 scale=True, inverse=True, freq='t', scalers=None):
        # size [seq_len, label_len, pred_len]
        # info
        if size == None:
            self.seq_len = 24 * 4
            self.label_len = 24 * 2
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]

        # init
        assert flag in ['pred']

        self.scale = scale
        self.inverse = inverse
        self.root_path = root_path
        self.data_path = data_path
        self.scalers = scalers
        self.freq = freq

        self.__read_data__()

    def __read_data__(self):

        '''
        df_raw.columns: ['date', ...(other features), target feature]
        '''

        if self.scalers is not None:
            # 外部传入（来自 ckpt）
            self.feat_scaler = self.scalers["feat"]
            self.target_scaler = self.scalers["target"]
            df_raw = fetch_influx_data()
            # df_raw = fetch_influx_data(start="2025-08-06T23:55:00+08:00",
            #                             stop="2025-08-07T16:10:00+08:00")
            border1 = len(df_raw) - self.seq_len
            border2 = len(df_raw)

        else:
            self.feat_scaler = StandardScaler()
            self.target_scaler = StandardScaler()
            df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))
            border1 = len(df_raw) - self.seq_len - 72 - 10
            border2 = len(df_raw) - 72- 10

        # 先保留 date 和 inverter_code（用于后面恢复）
        self.inverter = df_raw['inverter_code'][border1:border2].iloc[0]

        feature_cols = list(df_raw.columns[1:-1])  # 其余特征
        target_col = df_raw.columns[-1]  # 最后一列 = 目标

        # === 归一化其它特征 & 目标列 ===
        if self.scalers is None:
            self.feat_scaler.fit(df_raw[feature_cols].values)
            self.target_scaler.fit(df_raw[[target_col]].values)

        data_features = self.feat_scaler.transform(df_raw[feature_cols].values)
        data_target = self.target_scaler.transform(df_raw[[target_col]].values)

        # 拼接归一化后的逆变器列和其他列：dataframe --> numpy ndarray
        data_inverter = inverter_features(df_raw['inverter_code'])
        data = np.concatenate([data_inverter, data_features, data_target], axis=1)  # 拼接

        tmp_stamp = df_raw[['date']][border1:border2]
        tmp_stamp['date'] = pd.to_datetime(tmp_stamp.date)
        #pred_dates = pd.date_range(tmp_stamp.date.values[-1], periods=self.pred_len + 1, freq=self.freq)
        pred_dates = generate_pred_dates(tmp_stamp.date.values[-1], self.pred_len)

        df_stamp = pd.DataFrame(columns=['date'])
        df_stamp.date = list(tmp_stamp.date.values) + list(pred_dates)
        self.date = pd.to_datetime(df_stamp['date'].values)

        data_stamp = time_features((self.date), freq=self.freq)
        data_stamp = data_stamp.transpose(1, 0)

        data_x = data[border1:border2]  # 进行归一化\
        self.data_x = data_x
        if self.inverse:
            self.data_y = df_raw.values[border1:border2, 1:] # 保留历史目标列
        else:
            self.data_y = data[border1:border2]

        self.data_stamp = data_stamp

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]

        # seq_y 只提供 decoder 的前 label_len 步
        if self.inverse:
            seq_y = self.data_x[r_begin:r_begin + self.label_len]
        else:
            seq_y = self.data_y[r_begin:r_begin + self.label_len]

        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return len(self.data_x) - self.seq_len + 1 # Dataset_Pred 实际只会返回 1 个样本！

    def get_scaler(self):
        return self.feat_scaler, self.target_scaler

    def get_date(self):
        return self.date[-self.pred_len:]

    def get_node(self):
        return self.inverter

    def inverse_transform(self, data):
        return self.target_scaler.inverse_transform(data)

class Dataset_InvSta_Pred(Dataset):
    # 不含气象数据的预测

    def __init__(self, size=None, root_path=None, data_path=None, scale=True, inverse=True, target='eacToday',
                 flag='invsta_pred', freq='t', scalers=None, strict_scaler=False):
        # size [seq_len, label_len, pred_len]
        # info
        if size == None:
            self.seq_len = 24 * 4
            self.label_len = 24 * 2
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]

        # init
        assert flag in ['invsta_pred']

        self.freq = freq
        self.scale = scale
        self.inverse = inverse
        self.target = target
        self.scalers = scalers
        self.strict_scaler = strict_scaler
        self.__read_data__()

    def __read_data__(self):
        self.feat_scaler = StandardScaler()
        self.target_scaler = StandardScaler()

        '''
            df_raw.columns: ['date', 'inverter_code',...(other features), target feature]
        '''

        # 获取原始 dataframe
        # df_raw = fetch_influx_data()
        df_raw = fetch_influx_data(start="2025-08-05T23:55:00+08:00", stop="2025-08-06T16:10:00+08:00")

        # 只保留一个逆变器的数据（可根据需要修改）
        df_raw = df_raw[df_raw['inverter_code'] == df_raw['inverter_code'].iloc[1]]

        border1 = len(df_raw) - self.seq_len
        border2 = len(df_raw)

        # 先保留 date 和 inverter_code（用于后面恢复）
        self.inverter = df_raw['inverter_code'].iloc[1]

        feature_cols = list(df_raw.columns[2:-1])  # 其余特征
        target_col = df_raw.columns[-1]  # 最后一列 = 目标

        # === 2.1 归一化其它特征 ===
        self.feat_scaler.fit(df_raw[feature_cols].values)
        data_features = self.feat_scaler.transform(df_raw[feature_cols].values)

        # === 2.2 归一化目标列 ===
        self.target_scaler.fit(df_raw[[target_col]].values)
        data_target = self.target_scaler.transform(df_raw[[target_col]].values)

        # 拼接归一化后的逆变器列和其他列：dataframe --> numpy ndarray
        data_inverter = inverter_features(df_raw['inverter_code'])
        data = np.concatenate([data_inverter, data_features, data_target], axis=1)  # 拼接

        tmp_stamp = df_raw[['date']][border1:border2]
        tmp_stamp['date'] = pd.to_datetime(tmp_stamp.date)
        # pred_dates = pd.date_range(tmp_stamp.date.values[-1], periods=self.pred_len + 1, freq=self.freq)
        pred_dates = generate_pred_dates(tmp_stamp.date.values[-1], self.pred_len)

        df_stamp = pd.DataFrame(columns=['date'])
        df_stamp.date = list(tmp_stamp.date.values) + list(pred_dates)
        self.date = pd.to_datetime(df_stamp['date'].values)

        data_stamp = time_features((self.date), freq=self.freq)
        data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]  # 进行归一化
        if self.inverse:
            self.data_y = df_raw.values[border1:border2, 1:]  # 保留历史目标列
        else:
            self.data_y = data[border1:border2]

        self.data_stamp = data_stamp

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]

        # seq_y 只提供 decoder 的前 label_len 步
        if self.inverse:
            seq_y = self.data_x[r_begin:r_begin + self.label_len]
        else:
            seq_y = self.data_y[r_begin:r_begin + self.label_len]

        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return len(self.data_x) - self.seq_len + 1 # Dataset_Pred 实际只会返回 1 个样本！

    def get_date(self):
        return self.date[-self.pred_len:]

    def get_node(self):
        return self.inverter

    def inverse_transform(self, data):
        return self.target_scaler.inverse_transform(data)

class Dataset_Influx_Meteo_Pred(Dataset):
    # 包含气象数据的预测推理(batch_y的时间戳比batch_x更长，data需要拼接未来时间戳)

    def __init__(self, root_path, size=None, scale=True, inverse=True,
                 flag='influx_pred', freq='t', data_path=None, scalers=None,
                 station_id=None, latitude = None, longitude = None, inv_sncodes = None):
        # size: [seq_len, label_len, pred_len]
        if size is None:
            self.seq_len = 96
            self.label_len = 48
            self.pred_len = 48
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]

        # init
        assert flag in ['influx_pred']

        self.station_id = station_id
        self.latitude = latitude
        self.longitude = longitude
        self.inv_sncodes = inv_sncodes

        self.freq = freq
        self.scale = scale
        self.inverse = inverse
        self.root_path = root_path
        self.data_path = data_path
        self.scalers = scalers
        self.__read_data__()

    def __read_data__(self):
        '''
            df_raw.columns: ['date', 'inverter_code',...(other features), target feature]
        '''
        # 获取原始 dataframe
        # df_raw = fetch_influx_data() # 如果要运行古瑞瓦特的数据推理预测，需要重新写；现在是华为的数据集！！！！！！！！！！！！
        self.t0_energy = None
        if self.scalers is not None:
            # 外部传入（来自 ckpt）
            self.feat_scaler = self.scalers["feat_scaler"]
            self.target_scaler = self.scalers["target_scaler"]
            df_raw, self.t0_energy = merge_pgsql_and_meteo(seq_len=self.seq_len, pred_len=self.pred_len, type = 'inv',
                                                           longitude=self.longitude, latitude=self.latitude, t0= "2025-10-14 05:00:00",
                                                           station_id=self.station_id,inv_sncodes=self.inv_sncodes)
            # df_raw = merge_influx_and_meteo(
            #     start="2025-08-09T23:55:00+08:00",
            #     stop="2025-08-10T16:10:00+08:00", pred_len=self.pred_len, seq_len=self.seq_len,
            # )
            border1 = len(df_raw) - self.seq_len - self.pred_len
            border2 = len(df_raw)

        else:
            self.feat_scaler = StandardScaler()
            self.target_scaler = StandardScaler()
            df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))
            border1 = len(df_raw) - self.seq_len - self.pred_len- 720
            border2 = len(df_raw) - 720

        feature_cols = list(df_raw.columns[2:-1])  # 其余特征
        target_col = df_raw.columns[-1]  # 最后一列 = 目标

        # === 2.1 归一化其它特征 ===
        if self.scalers is None:
            self.feat_scaler.fit(df_raw[feature_cols].values)
            self.target_scaler.fit(df_raw[[target_col]].values)

        data_features = self.feat_scaler.transform(df_raw[feature_cols].values)
        data_target = self.target_scaler.transform(df_raw[[target_col]].values)

        # 拼接归一化后的逆变器列和其他列：dataframe --> numpy ndarray
        data_inverter = inverter_features(df_raw['inverter_code'], self.station_id)
        data = np.concatenate([data_inverter, data_features, data_target], axis=1)  # 拼接

        df_stamp = df_raw[['date']][border1:border2]
        self.date = pd.to_datetime(df_stamp['date'].values)
        data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
        data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]  # 进行归一化
        if self.inverse:
            self.data_y = df_raw.values[border1:border2, 1:]  # 保留历史目标列
        else:
            self.data_y = data[border1:border2]

        self.data_stamp = data_stamp

    def __len__(self):
        # return (len(self.data_x_all) - self.seq_len) // self.stride + 1
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def __getitem__(self, index):
        print("get item")
        # s_begin = index * self.stride        # 0, 96, 192, …
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]

        if self.inverse:
            seq_y = self.data_x[r_begin:r_end]
        else:
            seq_y = self.data_y[r_begin:r_end]

        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def get_scaler(self):
        return self.feat_scaler, self.target_scaler

    def get_t0_energy(self):
        return self.t0_energy

    def get_date(self):
        return self.date[-self.pred_len:]

    def inverse_transform(self, data):
        return self.target_scaler.inverse_transform(data)


class Dataset_Pgsql_Meteo_Pred(Dataset):
    # 包含气象数据的预测推理(batch_y的时间戳比batch_x更长，data需要拼接未来时间戳)

    def __init__(self, root_path, size=None, scale=True, inverse=True,
                 flag='pgsql_pred', freq='t', data_path=None, scalers=None,
                 station_id=None, latitude = None, longitude = None, inv_sncodes=None):
        # size: [seq_len, label_len, pred_len]
        if size is None:
            self.seq_len = 96
            self.label_len = 48
            self.pred_len = 48
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]

        # init
        assert flag in ['pgsql_pred']

        self.station_id = station_id
        self.latitude = latitude
        self.longitude = longitude
        self.inv_sncodes = inv_sncodes

        self.freq = freq
        self.scale = scale
        self.inverse = inverse
        self.root_path = root_path
        self.data_path = data_path
        self.scalers = scalers
        self.__read_data__()

    def __read_data__(self):
        '''
            df_raw.columns: ['date',...(other meteo features), target feature]
        '''
        self.t0_energy = None

        if self.scalers is not None:
            # 外部传入（来自 ckpt）
            self.feat_scaler = self.scalers["feat_scaler"]
            self.target_scaler = self.scalers["target_scaler"]
            df_raw, self.t0_energy = merge_pgsql_and_meteo(seq_len=self.seq_len, pred_len=self.pred_len, type = 'sta',
                                                           longitude=self.longitude, latitude=self.latitude, t0= "2025-10-06 06:45:00",
                                                           station_id=self.station_id,inv_sncodes=self.inv_sncodes)
            border1 = len(df_raw) - self.seq_len - self.pred_len
            border2 = len(df_raw)
        else: # 这段分支是有问题的，没起到什么作用
            self.feat_scaler = StandardScaler()
            self.target_scaler = StandardScaler()

            # 可以选择使用一个默认 csv 数据或伪造 df_raw
            file_path = os.path.join(self.root_path, self.data_path)
            if os.path.exists(file_path):
                df_raw = pd.read_csv(file_path)
            else:
                raise FileNotFoundError(
                    f"[ERROR] No scalers and no fallback dataset found at {file_path}"
                )

            border1 = len(df_raw) - self.seq_len - self.pred_len
            border2 = len(df_raw)


        feature_cols = list(df_raw.columns[1:-1])  # 其余特征
        target_col = df_raw.columns[-1]  # 最后一列 = 目标

        # === 2.1 归一化其它特征 ===
        if self.scalers is None:
            self.feat_scaler.fit(df_raw[feature_cols].values)
            self.target_scaler.fit(df_raw[[target_col]].values)

        data_features = self.feat_scaler.transform(df_raw[feature_cols].values)
        data_target = self.target_scaler.transform(df_raw[[target_col]].values)

        # 拼接归一化后的逆变器列和其他列：dataframe --> numpy ndarray
        data = np.concatenate([data_features, data_target], axis=1)  # 拼接

        df_stamp = df_raw[['date']][border1:border2]
        self.date = pd.to_datetime(df_stamp['date'].values)
        data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
        data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]  # 进行归一化
        if self.inverse:
            self.data_y = df_raw.values[border1:border2, 1:]  # 保留历史目标列
        else:
            self.data_y = data[border1:border2]

        self.data_stamp = data_stamp

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def __getitem__(self, index):
        print("get item")
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]

        if self.inverse:
            seq_y = self.data_x[r_begin:r_end]
        else:
            seq_y = self.data_y[r_begin:r_end]

        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def get_scaler(self):
        return self.feat_scaler, self.target_scaler

    def get_t0_energy(self):
        return self.t0_energy

    def get_date(self):
        return self.date[-self.pred_len:]

    def inverse_transform(self, data):
        return self.target_scaler.inverse_transform(data)