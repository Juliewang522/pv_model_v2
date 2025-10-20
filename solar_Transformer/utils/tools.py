import os

import numpy as np
import torch
import matplotlib.pyplot as plt
import pandas as pd

plt.switch_backend('agg')


def adjust_learning_rate(optimizer, epoch, args):

    if args.lradj == 'type1':       # 每个 epoch 学习率衰减为前一次的一半
        lr_adjust = {epoch: args.learning_rate * (0.5 ** ((epoch - 1) // 1))}
    elif args.lradj == 'type2':     #硬编码策略（常用于实验中手动控制每轮学习率）
        lr_adjust = {
            2: 5e-5, 4: 1e-5, 6: 5e-6, 8: 1e-6,
            10: 5e-7, 15: 1e-7, 20: 5e-8
        }
    if epoch in lr_adjust.keys():   # 当前 epoch 在设置的学习率字典中，就更新学习率
        lr = lr_adjust[epoch]
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr  # 遍历 optimizer 的参数组，更新每组的学习率。
        print('Updating learning rate to {}'.format(lr))


class EarlyStopping:
    def __init__(self, patience=7, verbose=False, delta=0, src_station = None, tgt_station = None):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf
        self.delta = delta
        self.src_station = src_station
        self.tgt_station = tgt_station

    def __call__(self, val_loss, model, path):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
        elif score < self.best_score + self.delta:
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, path):
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        if self.tgt_station is not None:
            model_path = os.path.join(path, self.src_station +  self.tgt_station+ '_checkpoint.pth')
        else :
            model_path = os.path.join(path, self.src_station + '_checkpoint.pth')
        torch.save(model.state_dict(), model_path)
        # 讨论两种save的方式，pretrain--src_chechpoint, tf--src_tgt_checkpoint
        self.val_loss_min = val_loss


# def visual(true, preds_q10=None, preds_q50=None, preds_q90=None,name='./pic/test.pdf'):
#     """
#     Results visualization
#     """
#     plt.figure()
#     plt.plot(true, label='GroundTruth', linewidth=1)
#     if preds_q50 is not None:
#         plt.plot(preds_q50, label='Prediction', linewidth=1)
#         plt.fill_between(
#             np.arange(len(preds_q10)),
#             preds_q10,
#             preds_q90,
#             alpha=0.25,
#             label='Interval (10–90%)'
#         )
#     plt.legend(loc='upper left', bbox_to_anchor=(1.02, 1), borderaxespad=0)
#     plt.xlabel('Time step')
#     plt.ylabel('Power')
#     plt.title('PV Forecast with Quantile Interval')
#     plt.savefig(name, dpi=300, bbox_inches='tight')


def visual(true, preds_q10=None, preds_q50=None, preds_q90=None, name='./pic/test.pdf'):
    plt.figure(figsize=(16, 8), dpi=300)
    plt.rcParams.update({'font.size': 12})

    # 画出中位预测和阴影区间（如果有的话）
    if preds_q50 is not None:
        plt.plot(preds_q50,color='tab:orange', label='Predicion', linewidth=1.8)

    # 检测真实值是否在置信区间内
    if preds_q10 is not None and preds_q90 is not None:
        safe_mask = np.isclose(true, preds_q10, atol=1e-3) & np.isclose(true, preds_q90, atol=1e-3)

        mask_out = (true < preds_q10) | (true > preds_q90) & (~safe_mask)  # 超出上下界的点

        # 打印所有超出范围的点的真实值与对应分位数值
        indices = np.where(mask_out)[0]

        print(name)
        for idx in indices:
            print(f"Index: {idx}, True: {true[idx]:.4f}, Q10: {preds_q10[idx]:.4f}, Q90: {preds_q90[idx]:.4f}")

        # 使用蒙版数组分别绘制“在区间内”和“超出区间”的真实值
        true_in  = np.ma.masked_where(mask_out, true)
        true_out = np.ma.masked_where(~mask_out, true)

        plt.plot(true_in,  color='tab:blue',  linewidth=1.5, label='Ground Truth (in-interval)')
        plt.plot(true_out, color='tab:red',   linewidth=1.5, label='Ground Truth (out-of-interval)')
        plt.fill_between(
            np.arange(len(preds_q10)),
            preds_q10,
            preds_q90,
            alpha=0.25,
            label='Prediction Interval (10–90%)'
        )
    else:
        # 如果没有区间，就只画普通的真实值
        plt.plot(true, color='blue', linewidth=1, label='Ground Truth')

    # 图例放外侧避免遮挡
    plt.legend(loc='upper left', bbox_to_anchor=(1.02, 1), borderaxespad=0)
    plt.xlabel('Time step')
    plt.ylabel('Power')
    plt.title('PV Forecast with Quantile Interval')
    plt.tight_layout()
    plt.savefig(name, dpi=300, bbox_inches='tight')
    plt.show()
