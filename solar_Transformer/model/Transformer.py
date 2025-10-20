import torch
import torch.nn as nn
from layers.Transformer_EncDec import Decoder, DecoderLayer, Encoder, EncoderLayer
from layers.SelfAttention import FullAttention, AttentionLayer
from layers.Embed import DataEmbedding


class Model(nn.Module):
    """
    Vanilla Transformer
    with O(L^2) complexity
    Paper link: https://proceedings.neurips.cc/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf
    """

    def __init__(self, configs):
        super(Model, self).__init__()
        self.pred_len = configs.pred_len

        self.enc_in = configs.enc_in
        self.dec_in = configs.dec_in
        self.c_out = configs.c_out

        # Embedding
        self.enc_embedding = DataEmbedding(self.enc_in, configs.d_model, configs.freq, configs.dropout)
        # Encoder
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, attention_dropout=configs.dropout),
                        configs.d_model, configs.n_heads),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation
                ) for _ in range(configs.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model)
        )
        # Decoder
        self.dec_embedding = DataEmbedding(self.dec_in, configs.d_model, configs.freq, configs.dropout)
        self.decoder = Decoder(
            [
                DecoderLayer(
                    AttentionLayer(
                        FullAttention(True, attention_dropout=configs.dropout),
                        configs.d_model, configs.n_heads),
                    AttentionLayer(
                        FullAttention(False, attention_dropout=configs.dropout),
                        configs.d_model, configs.n_heads),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation,
                )
                for _ in range(configs.d_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model),
            projection=nn.Linear(configs.d_model, configs.c_out, bias=True)
        )

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        # Embedding
        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        enc_out = self.encoder(enc_out, attn_mask=None)

        dec_out = self.dec_embedding(x_dec, x_mark_dec)
        dec_out = self.decoder(dec_out, enc_out, x_mask=None, cross_mask=None) # [B, L, D] --> [B, L, Q]

        return dec_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
        return out[:, -self.pred_len:, :]  # [B, L, Q]


if __name__ == '__main__':
    import torch
    from torch.utils.data import DataLoader

    from data_provider.data_loader import Dataset_Solar  # 根据你项目实际路径导入

    class Configs:
        root_path = r'C:\Users\admin\Desktop\data'  # 根据实际修改
        data_path = 'pv_met_merged3(eac)_time_code.csv'
        enc_in = 26        # 输入特征数（Encoder）
        dec_in = 26        # 输入特征数（Decoder）
        c_out = 3          # 输出特征数
        d_model = 512
        d_ff = 2048
        dropout = 0.1
        n_heads = 8
        e_layers = 2
        d_layers = 1
        pred_len = 96      # 要预测的时间步数量
        activation = 'relu'
        freq= 't'

        B = 32  # batch size
        seq_enc = 96  # encoder 序列长度
        seq_dec = 144  # decoder 输入长度（包含 label + pred）
        TimeF = 5
        seq_len = 96
        label_len = 48
        pred_len = 96

    configs = Configs()

    # === Step 2: 初始化数据集 ===
    dataset = Dataset_Solar(
        root_path=configs.root_path,
        data_path=configs.data_path,
        flag='train',
        size=(configs.seq_len, configs.label_len, configs.pred_len),
        freq=configs.freq
    )

    loader = DataLoader(dataset, batch_size=32, shuffle=False)
    batch_x, batch_y, batch_x_mark, batch_y_mark = next(iter(loader))

    batch_x = batch_x.float()
    batch_y = batch_y.float()
    batch_x_mark = batch_x_mark.float()
    batch_y_mark = batch_y_mark.float()

    # === Step 4: 构造 decoder 输入 ===
    dec_inp = torch.zeros_like(batch_y[:, -configs.pred_len:, :]).float()
    dec_inp = torch.cat([batch_y[:, :configs.label_len, :], dec_inp], dim=1).float()

    # 初始化模型并前向
    model = Model(configs)
    output = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)  # shape: [B, pred_len, q_out]

    print("✅ 模型输出维度:", output.shape)
    # 应为 [32, 96, 3]
