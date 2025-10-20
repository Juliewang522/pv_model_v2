import torch.nn as nn
import torch.nn.functional as F

class EncoderLayer(nn.Module):
    def __init__(self, attention, d_model, d_ff=None, dropout=0.1, activation="relu"):
        super(EncoderLayer, self).__init__()
        d_ff = d_ff or 4 * d_model
        self.attention = attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x, attn_mask=None):
        new_x = self.attention(
            x, x, x,
            attn_mask=attn_mask
        )
        x = x + self.dropout(new_x)

        y = x = self.norm1(x)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))

        return self.norm2(x + y)


class Encoder(nn.Module):
    def __init__(self, attn_layers, norm_layer=None):
        super(Encoder, self).__init__()
        self.attn_layers = nn.ModuleList(attn_layers)
        self.norm = norm_layer

    def forward(self, x, attn_mask=None):
        # x [B, L, D]
        for attn_layer in self.attn_layers:
            x = attn_layer(x, attn_mask=attn_mask)

        if self.norm is not None:
            x = self.norm(x)

        return x


class DecoderLayer(nn.Module):
    def __init__(self, self_attention, cross_attention, d_model, d_ff=None,
                 dropout=0.1, activation="relu"):
        super(DecoderLayer, self).__init__()
        d_ff = d_ff or 4 * d_model
        self.self_attention = self_attention
        self.cross_attention = cross_attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x, cross, x_mask=None, cross_mask=None):
        x = x + self.dropout(self.self_attention(
            x, x, x,
            attn_mask=x_mask,
        ))
        x = self.norm1(x)

        x = x + self.dropout(self.cross_attention(
            x, cross, cross,
            attn_mask=cross_mask,
        ))

        y = x = self.norm2(x)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))

        return self.norm3(x + y)


class Decoder(nn.Module):
    def __init__(self, layers, norm_layer=None, projection=None):
        super(Decoder, self).__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = norm_layer
        self.projection = projection

    def forward(self, x, cross, x_mask=None, cross_mask=None):
        for layer in self.layers:
            x = layer(x, cross, x_mask=x_mask, cross_mask=cross_mask)

        if self.norm is not None:
            x = self.norm(x)

        if self.projection is not None:
            x = self.projection(x)
        return x

if __name__ == '__main__':
    import torch
    from layers.SelfAttention import FullAttention, AttentionLayer

    # 模拟参数
    batch_size = 2
    d_model = 512
    d_ff = 2048
    n_heads = 8
    e_layers = 2
    d_layers = 1
    seq_len = 96

    # 输入张量
    enc_out = torch.randn(batch_size, seq_len, d_model)
    dec_out = torch.randn(batch_size, seq_len, d_model)

    # 创建 AttentionLayer
    enc_attn = AttentionLayer(
        FullAttention(mask_flag=False, attention_dropout=0.1),
        d_model=d_model, n_heads=n_heads
    )
    cross_attn = AttentionLayer(
        FullAttention(mask_flag=False, attention_dropout=0.1),
        d_model=d_model, n_heads=n_heads
    )
    self_attn = AttentionLayer(
        FullAttention(mask_flag=True, attention_dropout=0.1),
        d_model=d_model, n_heads=n_heads
    )

    # 测试 EncoderLayer
    encoder_layer = EncoderLayer(enc_attn, d_model=d_model, d_ff=d_ff)
    print("✅ EncoderLayer 输出:", encoder_layer(enc_out).shape)

    # 测试 Encoder
    encoder = Encoder([EncoderLayer(enc_attn, d_model, d_ff) for _ in range(e_layers)],
                      norm_layer=torch.nn.LayerNorm(d_model))
    enc_out = encoder(enc_out, attn_mask=None)
    print("✅ Encoder 输出:", enc_out.shape)

    # 测试 DecoderLayer
    decoder_layer = DecoderLayer(self_attn, cross_attn, d_model=d_model, d_ff=d_ff)
    print("✅ DecoderLayer 输出:", decoder_layer(dec_out, enc_out).shape)

    # 测试 Decoder
    decoder = Decoder([DecoderLayer(self_attn, cross_attn, d_model, d_ff) for _ in range(d_layers)],
                      norm_layer=torch.nn.LayerNorm(d_model),
                      projection=torch.nn.Linear(d_model, 1))
    dec_out = decoder(dec_out, enc_out, x_mask=None, cross_mask=None)
    print("✅ Decoder 输出:", dec_out.shape)  # 应为 [B, seq_len_dec, 1]
