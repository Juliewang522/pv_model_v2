from data_provider.data_loader import Dataset_SolarInverter, Dataset_SolarStation, Dataset_Pred, Dataset_Influx_Meteo_Pred, Dataset2_Growatt,Dataset_Pgsql_Meteo_Pred
from torch.utils.data import DataLoader

data_dict = {
    'SolarInverter': Dataset_SolarInverter,
    'SolarStation': Dataset_SolarStation,
    'SolarStationPac': Dataset2_Growatt,
}

def data_provider(args, flag, scalers):
    Data = data_dict[args.data]

    if flag == 'test':
        shuffle_flag = False
        drop_last = True
        batch_size = 1
    elif flag == 'pred':
        shuffle_flag = False
        drop_last = False
        batch_size = 1
        Data = Dataset_Pred
    elif flag == 'influx_pred':
        shuffle_flag = False
        drop_last = False
        batch_size = 1
        Data = Dataset_Influx_Meteo_Pred
    elif flag == 'pgsql_pred':
        shuffle_flag = False
        drop_last = False
        batch_size = 1
        Data = Dataset_Pgsql_Meteo_Pred
    else:
        shuffle_flag = True
        drop_last = True
        batch_size = args.batch_size

    if args.is_training:
        # 实时训练时的数据加载
        data_set = Data(
            root_path=args.root_path,
            data_path=args.data_path,
            flag=flag,
            size=[args.seq_len, args.label_len, args.pred_len],
            scalers=scalers,
            station_id = args.station_id
        )
    else:
        data_set = Data(
            root_path=args.root_path,
            data_path=args.data_path,
            flag=flag,
            size=[args.seq_len, args.label_len, args.pred_len],
            scalers=scalers,
            station_id=args.station_id,
            latitude=args.latitude,
            longitude=args.longitude,
            inv_sncodes=args.inv_sncodes
        )

    print(flag, len(data_set))
    data_loader = DataLoader(
        data_set,
        batch_size=batch_size,
        shuffle=shuffle_flag,
        drop_last=drop_last)
    return data_set, data_loader
