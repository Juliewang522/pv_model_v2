import numpy as np
import torch
import torch.nn.functional as F

def NMAE(pred, true, capacity):
    return np.mean(np.abs((pred - true)/capacity))

def NMSE(pred, true, capacity):
    return np.mean(((pred - true)/capacity) ** 2)

def NRMSE(pred, true, capacity):
    return np.sqrt(NMSE(pred, true, capacity))

def R2(pred, true):
    mse = np.mean((pred - true) ** 2)
    var = np.mean((true - np.mean(true)) ** 2)
    return 1- (mse / var)

def MAPE(pred, true, capacity = None):
    if capacity is not None:
        mask = true > 0.05 * capacity
    else:
        mask = true > 10
    return np.mean(np.abs((pred[mask] - true[mask]) / true[mask]))

def calculate_common_losses(pred, true) :
    """Calculate losses common to train, and val"""
    pred = torch.from_numpy(pred)
    true = torch.from_numpy(true)
    return F.mse_loss(pred, true), F.l1_loss(pred, true)

def metric_pac(pred, true, capacity):
    nmae = NMAE(pred, true, capacity)
    nrmse = NRMSE(pred, true, capacity)
    r2 = R2(pred, true)
    mape = MAPE(pred, true, capacity)

    return nmae, nrmse, r2, mape

def metric_eac(pred, true):
    r2 = R2(pred, true)
    mape = MAPE(pred, true) # !!!!!!!!!!!!!!!!!!!!!!!!!!!!!

    return  r2, mape


if __name__ == '__main__':
    import pandas as pd
    df = pd.read_csv(r"C:\Users\admin\Desktop\Project\solarModel\solar_Transformer\utils\prediction.csv")  # 路径按需替换
    pred1 = df["pred1"].values
    pred2 = df["pred2"].values
    true = df["TRUE"].values

    preds1 = np.array(pred1)
    preds2 = np.array(pred2)
    trues = np.array(true)
    capacity = 1770
    #ispac = False
    ispac = True

    # 计算指标
    if ispac:
        nmae, nrmse, r2, mape = metric_pac(preds1, true, capacity)
        nmae_2, nrmse_2, r2_2, mape_2 = metric_pac(preds2, true, capacity)


        # 打印结果
        print(f"version1_predict: NMAE={nmae:.4f},NRMSE ={nrmse:.4f},R2={r2:.4f}, MAPE={mape:.2%}")
        print(f"version2_predict: NMAE={nmae_2:.4f},NRMSE ={nrmse_2:.4f},R2={r2_2:.4f}, MAPE={mape_2:.2%}")
        print(f"ACC = {1 - mape:.2%}, {1 - mape_2:.2%}")
    else :
        r2, mape = metric_eac(preds1, true)

        print(f"R2  = {r2:.4f}")
        print(f"MAPE = {mape:.2%}")
        print(f"ACC = {1-mape:.2%}")

if __name__ == '__main__':
    import pandas as pd
    df = pd.read_csv(r"C:\Users\admin\Desktop\data\StationData\version1\FS10100003_invsta_meteo_15min.csv")

    df["capacity"] = 2100

    output_path = r"C:\Users\admin\Desktop\data\StationData\version1\FS10100003_invsta_meteo_15min_cap.csv"
    df.to_csv(output_path, index=False)