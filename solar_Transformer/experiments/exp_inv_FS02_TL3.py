from data_provider.data_factory import data_provider
from utils.tools import EarlyStopping, adjust_learning_rate, visual
from utils.metrics import metric_pac
from utils.quantile import QuantileLoss
from utils.pgsql import write_df_to_pg
from model import Transformer
import torch
import torch.nn as nn
from torch import optim
import os
import time
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

"""
基于预训练Transformer模型的迁移学习实验
实现特征提取式迁移学习：冻结预训练模型的前面层，只训练后面层
"""

class Exp_TL3(object):
    def __init__(self, args):
        self.args = args
        self.model_dict = {
            'Transformer': Transformer,
            'iTransformer': Transformer,
        }
        self.device = self._acquire_device()
        self.model = self._build_model().to(self.device)

    def _acquire_device(self):
        if self.args.use_gpu:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(self.args.gpu)
            device = torch.device('cuda:{}'.format(self.args.gpu))
            print('Use GPU: cuda:{}'.format(self.args.gpu))
        else:
            device = torch.device('cpu')
            print('Use CPU')
        return device

    def _build_model(self):
        model = self.model_dict[self.args.model].Model(self.args).float()
        return model


    def _load_pretrained_model(self, pretrained_path):
        """加载预训练模型"""
        print(f"Loading pretrained model from: {pretrained_path}")

        checkpoint_path = os.path.join(pretrained_path, self.args.src_station + '_checkpoint.pth')
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Pretrained model not found at {checkpoint_path}")

        # 加载模型权重
        pretrained_state = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(pretrained_state)
        print("✅ Pretrained model loaded successfully")

    def _modify_model_architecture(self):
        """
        修改模型架构 - 替换最后的投影层
        类似于PV2_TL3.py中的model.pop()操作和添加新层
        """
        print("🔧 Modifying model architecture...")

        # 保存原始投影层的配置信息
        if hasattr(self.model.decoder, 'projection'):
            original_projection = self.model.decoder.projection
            in_features = original_projection.in_features
            out_features = self.args.c_out  # 确保输出维度正确

            # 创建新的投影层序列
            new_projection = nn.Sequential(
                nn.Linear(in_features, in_features // 2),  # 中间层
                #nn.ReLU(),
                nn.LeakyReLU(negative_slope=0.001, inplace=True),
                nn.Dropout(0.5),
                nn.Linear(in_features // 2, out_features)  # 最终输出层
            )

            # 替换原始投影层
            self.model.decoder.projection = new_projection
            print(f"   - Replaced projection layer: {in_features} -> {in_features // 2} -> {out_features}")

        # 将新的投影层移到正确的设备
        self.model.decoder.projection = self.model.decoder.projection.to(self.device)

    def _freeze_pretrained_layers(self):
        """第一阶段：冻结预训练层，只训练新增层"""
        print("❄️ Stage 1: Freezing pretrained layers...")

        # 冻结编码器
        if hasattr(self.model, 'encoder'):
            for param in self.model.encoder.parameters():
                param.requires_grad = False
            print("   - Encoder frozen")

        if hasattr(self.model, 'enc_embedding'):
            for param in self.model.enc_embedding.parameters():
                param.requires_grad = False
            print("   - Encoder embedding frozen")

        # 冻解码器的注意力层和norm层
        if hasattr(self.model, 'decoder'):
            if hasattr(self.model.decoder, 'layers'):
                for layer in self.model.decoder.layers:
                    for param in layer.parameters():
                        param.requires_grad = False
                print("   - Decoder attention layers frozen")

            if hasattr(self.model.decoder, 'norm'):
                for param in self.model.decoder.norm.parameters():
                    param.requires_grad = False
                print("   - Decoder norm layer frozen")

            # 只有新的投影层保持可训练
            if hasattr(self.model.decoder, 'projection'):
                for param in self.model.decoder.projection.parameters():
                    param.requires_grad = True
                print("   - New projection layer trainable")

        if hasattr(self.model, 'dec_embedding'):
            for param in self.model.dec_embedding.parameters():
                param.requires_grad = False
            print("   - Decoder embedding frozen")

        self._print_parameter_stats("Stage 1")

    def _unfreeze_partial_layers(self):
        """第二阶段：仅解冻decoder层进行微调（适合小数据集）"""
        print("🔥 Stage 2: Unfreezing decoder layers only for fine-tuning...")

        # 确保编码器仍然冻结
        if hasattr(self.model, 'encoder'):
            for param in self.model.encoder.parameters():
                param.requires_grad = False
            print("   - Encoder remains frozen")

        if hasattr(self.model, 'enc_embedding'):
            for param in self.model.enc_embedding.parameters():
                param.requires_grad = False
            print("   - Encoder embedding remains frozen")

        if hasattr(self.model, 'decoder'):
            if hasattr(self.model.decoder, 'layers'):
                for layer in self.model.decoder.layers:
                    for param in layer.parameters():
                        param.requires_grad = False
                print("   - Decoder attention layers frozen")

            if hasattr(self.model.decoder, 'norm'):
                for param in self.model.decoder.norm.parameters():
                    param.requires_grad = False
                print("   - Decoder norm layer frozen")

            # 只有新的投影层保持可训练
            if hasattr(self.model.decoder, 'projection'):
                for param in self.model.decoder.projection.parameters():
                    param.requires_grad = True
                print("   - New projection layer trainable")

        # 解冻解码器嵌入层
        if hasattr(self.model, 'dec_embedding'):
            for param in self.model.dec_embedding.parameters():
                param.requires_grad = False
            print("   - Decoder embedding unfrozen")

        self._print_parameter_stats("Stage 2")


    def _get_data(self, flag: str, scalers: dict | None = None):
        data_set, data_loader = data_provider(self.args, flag, scalers)
        return data_set, data_loader

    def _select_optimizer(self):
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        model_optim = optim.Adam(trainable_params, lr=self.args.learning_rate)
        print(f"🚀 Optimizer created with {len(trainable_params)} parameter groups")
        return model_optim

    def _select_criterion(self):
        criterion = QuantileLoss()
        return criterion

    def _print_parameter_stats(self, stage):
        """统计参数情况"""
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        frozen_params = total_params - trainable_params

        print(f"📊 {stage} Parameter Statistics:")
        print(f"   - Total parameters: {total_params:,}")
        print(f"   - Trainable parameters: {trainable_params:,} ({trainable_params / total_params * 100:.2f}%)")
        print(f"   - Frozen parameters: {frozen_params:,} ({frozen_params / total_params * 100:.2f}%)")

    def vali(self, vali_data, vali_loader, criterion):
        total_loss = []
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                if self.args.with_meteo:
                    # decoder input(meteo)
                    dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                    nwp_forecast = batch_y[:, -self.args.pred_len:, self.args.met_start_idx:self.args.met_end_idx]
                    dec_inp[..., self.args.met_start_idx:self.args.met_end_idx] = nwp_forecast.float()
                    dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                else:
                    # decoder input(no meteo)
                    dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                    dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                # encoder - decoder
                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                f_dim = -1
                outputs = outputs[:, -self.args.pred_len:, :]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                pred = outputs.detach().cpu()
                true = batch_y.detach().cpu()

                loss = criterion(pred, true)

                total_loss.append(loss)
        total_loss = np.average(total_loss)
        self.model.train()
        return total_loss

    def _train_stage(self, stage_name, train_loader, vali_data, vali_loader, test_data, test_loader,
                     criterion, epochs, learning_rate, patience, path):
        """单个训练阶段的通用函数"""
        print(f"\n🎯 Starting {stage_name}...")
        print(f"   - Epochs: {epochs}")
        print(f"   - Learning rate: {learning_rate}")
        print(f"   - Patience: {patience}")

        model_optim = self._select_optimizer()
        early_stopping = EarlyStopping(patience=patience, verbose=True,
                                       tgt_station = self.args.tgt_station, src_station = self.args.src_station)

        train_steps = len(train_loader)
        time_now = time.time()

        for epoch in range(epochs):
            iter_count = 0
            train_loss = []

            self.model.train()
            epoch_time = time.time()

            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()

                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                if self.args.with_meteo:
                    dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                    nwp_forecast = batch_y[:, -self.args.pred_len:, self.args.met_start_idx:self.args.met_end_idx]
                    dec_inp[..., self.args.met_start_idx:self.args.met_end_idx] = nwp_forecast.float()
                    dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                else:
                    dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                    dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                f_dim = -1
                outputs = outputs[:, -self.args.pred_len:, :]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                loss = criterion(outputs, batch_y)
                train_loss.append(loss.item())

                if (i + 1) % 200 == 0:
                    print(f"\t{stage_name} - iters: {i + 1}, epoch: {epoch + 1} | loss: {loss.item():.7f}")
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((epochs - epoch) * train_steps - i)
                    print(f'\tspeed: {speed:.4f}s/iter; left time: {left_time:.4f}s')
                    iter_count = 0
                    time_now = time.time()

                loss.backward()
                model_optim.step()

            print(f"{stage_name} - Epoch: {epoch + 1} cost time: {time.time() - epoch_time:.2f}s")
            train_loss = np.average(train_loss)
            vali_loss = self.vali(vali_data, vali_loader, criterion)
            test_loss = self.vali(test_data, test_loader, criterion)

            print(f"{stage_name} - Epoch: {epoch + 1}, Steps: {train_steps} | "
                  f"Train Loss: {train_loss:.7f} Vali Loss: {vali_loss:.7f} Test Loss: {test_loss:.7f}")

            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print(f"{stage_name} - Early stopping triggered")
                break

        # 加载该阶段的最佳模型
        best_model_path = os.path.join(path, self.args.src_station + self.args.tgt_station + '_checkpoint.pth')
        self.model.load_state_dict(torch.load(best_model_path))
        print(f"✅ {stage_name} completed!")

    def TF_train(self, setting):
        """
        逐步解冻微调的迁移学习训练函数
        """
        # 加载预训练模型
        src_path = os.path.join(self.args.checkpoints + setting)
        pretrained_scalers = self._load_pretrained_model(src_path)

        # 修改模型架构
        self._modify_model_architecture()

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        # 获取数据
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        criterion = self._select_criterion()

        print(f"🎯 Starting Progressive Transfer Learning for {setting}")
        print(f"📋 Training configuration:")
        print(f"   - Source model: {src_path}")
        print(f"   - Target setting: {setting}")

        # ===== 第一阶段：冻结预训练层训练 =====
        self._freeze_pretrained_layers()
        self._train_stage(
            stage_name="Stage 1 (Frozen Training)",
            train_loader=train_loader,
            vali_data=vali_data,
            vali_loader=vali_loader,
            test_data=test_data,
            test_loader=test_loader,
            criterion=criterion,
            epochs=self.args.train_epochs,
            learning_rate=self.args.learning_rate,
            patience=self.args.patience,
            path=path
        )

        # ===== 第二阶段：解冻所有层微调 =====
        self._unfreeze_partial_layers()
        self._train_stage(
            stage_name="Stage 2 (Full Fine-tuning)",
            train_loader=train_loader,
            vali_data=vali_data,
            vali_loader=vali_loader,
            test_data=test_data,
            test_loader=test_loader,
            criterion=criterion,
            epochs=0,                   # 不能全为false 而是通过设置epoch=0！！！！！！！！！！！！！！！
            learning_rate=0.0001,
            patience=self.args.patience,
            path=path
        )

        print(f"✅ Progressive Transfer Learning completed! Best model saved at: {path}/checkpoint.pth")
        return self.model

    def test(self, setting, test=0):
        test_data, test_loader = self._get_data(flag='test')
        if test:
            print('loading model')
            path = os.path.join(self.args.checkpoints + setting, self.args.src_station + self.args.tgt_station + '_checkpoint.pth')
            self.model.load_state_dict(torch.load(path))

        preds = []
        trues = []

        folder_path = './test_results_TF/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                if self.args.with_meteo:
                    # decoder input(meteo)
                    dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                    nwp_forecast = batch_y[:, -self.args.pred_len:, self.args.met_start_idx:self.args.met_end_idx]
                    dec_inp[..., self.args.met_start_idx:self.args.met_end_idx] = nwp_forecast.float()
                    dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                else :
                    # decoder input(no meteo)
                    dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                    dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                # encoder - decoder
                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                f_dim = -1
                outputs = outputs[:, -self.args.pred_len:, :]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()

                if self.args.inverse:
                    out_shape = outputs.shape
                    outputs = outputs.reshape(-1, 1)
                    batch_shape = batch_y.shape
                    outputs = test_data.inverse_transform(outputs).reshape(out_shape)
                    batch_y = test_data.inverse_transform(batch_y.squeeze(0)).reshape(batch_shape)

                pred = outputs
                pred = np.clip(pred, 0, None)
                true = batch_y

                preds.append(pred)
                trues.append(true)

                if i % 1000 == 0:
                    input = batch_x.detach().cpu().numpy()
                    if self.args.inverse:
                        shape = input[:, :, -1:].shape
                        input = test_data.inverse_transform(input[:, :, -1:].squeeze(0)).reshape(shape)
                    gt = np.concatenate((input[0, :, -1], true[0, :, -1]), axis=0)
                    pd_q10 = np.concatenate((input[0, :, -1], pred[0, :, 0]), axis=0)
                    pd_q50 = np.concatenate((input[0, :, -1], pred[0, :, 1]), axis=0)
                    pd_q90 = np.concatenate((input[0, :, -1], pred[0, :, -1]), axis=0)
                    visual(gt, pd_q10, pd_q50, pd_q90, os.path.join(folder_path, self.args.type + str(i) + '.pdf'))  # mark TF

        preds = np.array(preds)
        trues = np.array(trues)
        print('test shape:', preds.shape, trues.shape)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
        print('test shape:', preds.shape, trues.shape)


        preds = preds[..., 1:2]
        nmae, nrmse, r2, mape = metric_pac(preds, trues, self.args.capacity)
        print('nmae:{:.4f}, nrmse:{:.4f}, r2:{:.4f}, mape:{:.2%},'.format(nmae, nrmse, r2, mape))
        f = open("result_long_term_forecast.txt", 'a', encoding="utf-8")
        f.write(setting + "  \n")
        f.write('nmae:{:.4f}, nrmse:{:.4f}, r2:{:.4f}, mape:{:.2%},'.format(nmae, nrmse, r2, mape))
        f.write('\n')
        f.write('\n')
        f.close()

        return

    def predict(self, setting, load=False, mode="online"):
        scalers = None

        if load:
            path = os.path.join(self.args.checkpoints, setting)
            # 迁移学习模型加载：使用源站+目标站命名
            best_model_path = os.path.join(path, self.args.src_station + self.args.tgt_station + '_checkpoint.pth')
            self._modify_model_architecture()

            state = torch.load(best_model_path)
            self.model.load_state_dict(state, strict=True)
            print(f"[INFO] Model loaded from {best_model_path}")

            # 加载目标站的scalers
            scaler_path = os.path.join(path, self.args.tgt_station + '_scalers.pth')
            if mode == "online":
                if os.path.exists(scaler_path):
                    scalers = torch.load(scaler_path)
                    print(f"[INFO] Scalers loaded from {scaler_path}")
                else:
                    print("[WARN] Scalers file not found, scalers=None")

        # 获取预测数据
        pred_data, pred_loader = self._get_data(flag='influx_pred', scalers=scalers)

        preds = []
        self.model.eval()

        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(pred_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                if self.args.with_meteo:
                    # decoder input(meteo)
                    dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                    nwp_forecast = batch_y[:, -self.args.pred_len:, self.args.met_start_idx:self.args.met_end_idx]
                    dec_inp[..., self.args.met_start_idx:self.args.met_end_idx] = nwp_forecast.float()
                    dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                else:
                    # decoder input(no meteo)
                    dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                    dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                # encoder - decoder
                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                outputs = outputs.detach().cpu().numpy()

                if pred_data.scale and self.args.inverse:
                    shape = outputs.shape
                    outputs = pred_data.inverse_transform(outputs.squeeze(0)).reshape(shape)

                outputs = np.clip(outputs, 0, None)
                preds.append(outputs)

        preds = np.array(preds)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])

        # 结果保存
        folder_path = './station_results_TL/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        #np.save(folder_path + 'real_prediction.npy', preds)

        # 保存为CSV并写入数据库
        print(preds.shape)
        first_pred = preds[0].squeeze()
        date = pred_data.get_date()
        print("datetime shape:", len(pred_data.get_date()))
        print("t0_energy:", pred_data.get_t0_energy())

        # 构建PAC长格式数据
        pac_long = pd.DataFrame({
            'report_time': date,
            'station_id': self.args.station_id,
            'attribute': 'pac',
            'value': first_pred[:, 1],  # 中位数预测
        })

        # 构建EAC长格式数据
        eac_long = pd.DataFrame({
            'report_time': date,
            'station_id': self.args.station_id,
            'attribute': 'eac_today'
        })

        eac_long['report_time'] = pd.to_datetime(eac_long['report_time'])
        eac_long['value'] = (pac_long['value'].clip(lower=0)) * (15 / 60.0)

        # 按时间排序后累计
        eac_long = eac_long.sort_values(['report_time'])
        eac_long['value'] = eac_long.groupby([eac_long['report_time'].dt.date])['value'].cumsum()

        # 添加初始发电量
        t0 = pred_data.get_t0_energy()
        first_day = eac_long['report_time'].dt.floor('D').min()
        eac_long.loc[eac_long['report_time'].dt.floor('D') == first_day, 'value'] += t0

        # 合并数据
        df_long = pd.concat([pac_long, eac_long], ignore_index=True)
        df_long = df_long[['report_time', 'station_id', 'attribute', 'value']]

        # 写入数据库
        #write_df_to_pg(df_long)

        # 合并预测和真实数据并可视化
        from data_provider.optimized_pgsql_data import PGSQLDataFetcher
        from utils.metrics import metric_eac

        with PGSQLDataFetcher() as fetcher:
            merged_df = fetcher.merge_prediction_with_real(df_long, self.args.station_id, self.args.seq_len)

        true_pac = merged_df["pac_y"].to_numpy(dtype=float)
        pred_pac = merged_df["pac"].to_numpy(dtype=float)
        true_eac_today = merged_df["eac_today_y"].to_numpy(dtype=float)
        pred_eac_today = merged_df["eac_today"].to_numpy(dtype=float)

        visual(true=true_pac, preds_q50=pred_pac,
               name=os.path.join(folder_path, 'pac.pdf'))
        visual(true=true_eac_today, preds_q50=pred_eac_today,
               name=os.path.join(folder_path, 'eac_today_y.pdf'))

        # 计算评估指标
        nmae, nrmse, r2, mape = metric_pac(pred_pac, true_pac, self.args.capacity)
        print('PAC Metrics - nmae:{:.4f}, nrmse:{:.4f}, r2:{:.4f}, mape:{:.2%}'.format(nmae, nrmse, r2, mape))

        r2, mape = metric_eac(true_eac_today, pred_eac_today)
        print('EAC Metrics - r2:{:.4f}, mape:{:.2%}'.format(r2, mape))

        # 保存为CSV
        csv_path = os.path.join(folder_path, 'real_prediction.csv')
        merged_df.to_csv(csv_path, index=False)
        print(f"[INFO] Results saved to {csv_path}")

        return



if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--is_training', type=int, default=0, help='status')
    parser.add_argument('--do_predict', type=int, default=1, help='status')
    parser.add_argument('--tgt_station', type=str, default='立能派2号厂房光伏发电站_prod_24h')
    parser.add_argument('--src_station', type=str, default='立能派四百亩光伏发电站_prod_24h')
    parser.add_argument('--model', type=str, default='Transformer')
    parser.add_argument('--data', type=str, default='SolarInverter')
    parser.add_argument('--station_id', type=int, default='1941310480876609537')   # 注意区分 int 和 str
    parser.add_argument('--capacity', type=int, default='1770')
    parser.add_argument('--latitude', type=int, default=23.67)
    parser.add_argument('--longitude', type=int, default=116.16)
    parser.add_argument('--inv_sncodes', type=str, default='6T2559050609')

    parser.add_argument('--root_path', type=str, default=r'C:\Users\admin\Desktop\data\StationData\version2_prod')  # 改成你自己的路径
    parser.add_argument('--data_path', type=str, default='FS10100002_invsta_meteo_15min.csv')
    parser.add_argument('--target', type=str, default='pac')  # 设置你要预测的特征名
    parser.add_argument('--type', type=str, default='data_raw')

    # GPU
    parser.add_argument('--use_gpu', type=bool, default=True, help='use gpu')
    parser.add_argument('--gpu', type=int, default=0, help='gpu')

    parser.add_argument('--enc_in', type=int, default=30)
    parser.add_argument('--dec_in', type=int, default=30)
    parser.add_argument('--c_out', type=int, default=3)
    parser.add_argument('--met_start_idx', type=int, default=15)
    parser.add_argument('--met_end_idx', type=int, default=29)
    parser.add_argument('--activation', type=str, default='leakyrelu')
    parser.add_argument('--lradj', type=str, default='type1', help='adjust learning rate')
    parser.add_argument('--freq', type=str, default='t', help='freq for time features encoding')

    parser.add_argument('--seq_len', type=int, default=156)
    parser.add_argument('--label_len', type=int, default=52)
    parser.add_argument('--pred_len', type=int, default=52)
    parser.add_argument('--e_layers', type=int, default=2)
    parser.add_argument('--d_layers', type=int, default=1)
    parser.add_argument('--d_model', type=int, default=128)
    parser.add_argument('--d_ff', type=int, default=512)
    parser.add_argument('--n_heads', type=int, default=4)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--learning_rate', type=float, default=0.001)
    parser.add_argument('--train_epochs', type=int, default=8)
    parser.add_argument('--patience', type=int, default=3)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--inverse', action='store_true', default=True)
    parser.add_argument('--with_meteo', default=True)
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/')

    args = parser.parse_args([])  # 空参数列表，适合脚本直接运行
    args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False

    # 设置实验名（模型名 + 预测长度等）
    setting = '{}_{}_sl{}_ll{}_pl{}'.format(args.src_station, args.model, args.seq_len, args.label_len, args.pred_len)

    # 运行训练
    exp = Exp_TL3(args)  # set experiments

    if args.is_training:
        print('>>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(setting))
        exp.TF_train(setting)

        print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
        exp.test(setting,test=1)

    if args.do_predict:
        print('>>>>>>>predicting : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
        exp.predict(setting, True)






