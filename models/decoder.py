# Research version derived from Informer2020 (https://github.com/zhouhaoyi/Informer2020).
# This file is part of the modified 2023 research implementation; see LICENSE.
import torch
import torch.nn as nn
import torch.nn.functional as F
'''
每个DecoderLayer的内部，还包括：

一个self-attention；
一个cross-attention，负责target sequence和source sequence的交互用的；
两个conv1，是512 -> 2048 -> 512用的，类似FFN；
三个layer norm
一个dropout
'''
class DecoderLayer(nn.Module):
    def __init__(self, self_attention, cross_attention, d_model, d_ff=None,
                 dropout=0.1, activation="relu"):
        super(DecoderLayer, self).__init__()
        d_ff = d_ff or 4*d_model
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
            attn_mask=x_mask
        )[0])
        x = self.norm1(x)

        x = x + self.dropout(self.cross_attention(
            x, cross, cross,
            attn_mask=cross_mask
        )[0])

        y = x = self.norm2(x)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1,1))))
        y = self.dropout(self.conv2(y).transpose(-1,1))

        return self.norm3(x+y)

class Decoder(nn.Module):
    def __init__(self, layers, norm_layer=None):
        super(Decoder, self).__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = norm_layer

    def forward(self, x, cross, x_mask=None, cross_mask=None):
        for layer in self.layers:
            #调用model.py中，self.decoder = Decoder的第一层，DecoderLayer
            #这里的cross是编码器的输出
            x = layer(x, cross, x_mask=x_mask, cross_mask=cross_mask)

        #self.norm是一个torch.nn.LayerNorm层，它对输入数据x进行了层归一化（Layer Normalization）。
        #一般来说，对于形状为 (batch_size, sequence_length, d_model) 的张量，层归一化是在最后一个维度 d_model 上进行计算。
        if self.norm is not None:
            x = self.norm(x)

        return x