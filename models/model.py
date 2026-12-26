# Research version derived from Informer2020 (https://github.com/zhouhaoyi/Informer2020).
# This file is part of the modified 2023 research implementation; see LICENSE.
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.masking import TriangularCausalMask, ProbMask
from models.encoder import Encoder, EncoderLayer, ConvLayer, EncoderStack
#10/18 from models.encoderQKV import EncoderQKV, EncoderLayer, ConvLayer, EncoderStack

from models.decoder import Decoder, DecoderLayer
from models.attn import FullAttention, ProbAttention, AttentionLayer
from models.embed import DataEmbedding

class Informer(nn.Module):
    '''
    enc_in,dec_in,c_out:7
    out_len:24

    '''
    def __init__(self, enc_in, dec_in, c_out, seq_len, label_len, out_len, 
                factor=5, d_model=512, n_heads=8, e_layers=3, d_layers=2, d_ff=512, 
                dropout=0.0, attn='prob', embed='fixed', freq='h', activation='gelu', 
                output_attention = False, distil=True, mix=True,
                device=torch.device('cuda:0')):
        super(Informer, self).__init__()
        self.pred_len = out_len
        self.attn = attn
        self.output_attention = output_attention

        # Encoding
        self.enc_embedding = DataEmbedding(enc_in, d_model, embed, freq, dropout)
        self.dec_embedding = DataEmbedding(dec_in, d_model, embed, freq, dropout)

        #10/16 需要重设输入的维度，变为1，只保留CLOSE一个指标
        self.enc_Q_embedding = DataEmbedding(1, d_model, embed, freq, dropout)

        # Attention
        Attn = ProbAttention if attn=='prob' else FullAttention

        '''
        1、这个代码段创建了一个名为 self.encoder 的编码器模块，它由多个编码器层（EncoderLayer）组成。
        
        2、编码器层（EncoderLayer）：编码器包含 e_layers 个编码器层，每个编码器层由以下组件构成：

            注意力层（AttentionLayer）：这是自注意力层，它使用了一个自定义的注意力模块 Attn来计算注意力权重。
            注意力权重用于捕捉输入序列中不同位置的重要性，
            
            d_model：表示模型的维度，通常是注意力模型的输出维度。
            n_heads：表示注意力头数，通常是多头注意力机制的头数。
            d_ff：表示前馈神经网络中隐藏层的维度。
            dropout：表示应用于注意力和前馈神经网络的 dropout 概率。
            activation：表示前馈神经网络中的激活函数，通常是 ReLU。
            
        3、  卷积层（ConvLayer）：如果 distil 为 True，如果使用了知识蒸馏（distillation）技术，
        那么在每个编码器层之间还会插入一个卷积层。则添加了卷积层。
        卷积层通常用于提取序列中的局部特征，以便更好地捕捉输入序列的特征。即，可以通过学习局部特征来提高模型的性能。
        这是一种模型简化的技巧之一。卷积操作有助于提取输入序列中的局部特征，从而可以减少模型的参数数量，并加速模型的训练和推理。
        
        4、标准化层，或归一化层（norm_layer）：用于对编码器的输出进行标准化，以提高模型的训练稳定性。

        5、distil 是一个布尔值，用于控制是否使用蒸馏（knowledge distillation）技术。
        蒸馏是一种模型压缩技术，通常用于将一个较大且复杂的模型（教师模型）的知识传递给一个较小的模型（学生模型），以减少模型的计算资源需求，同时保持模型性能。
        
        因此，distil 参数的作用是控制编码器模型是否采用蒸馏技术，以减小模型的规模和计算复杂度。
        这有助于在资源有限的环境中部署模型，同时尽量保持模型性能。
        
        6、总之，这段代码定义了一个多层编码器，每个编码器层由自注意力层和前馈神经网络组成。
        '''

        # Encoder
        #10/18 self.encoderQKV = EncoderQKV(
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(Attn(False, factor, attention_dropout=dropout, output_attention=output_attention), 
                                d_model, n_heads, mix=False),
                    d_model,
                    d_ff,
                    dropout=dropout,
                    activation=activation
                ) for l in range(e_layers)
            ],
            [
                ConvLayer(
                    d_model
                ) for l in range(e_layers-1)
            ] if distil else None,
            norm_layer=torch.nn.LayerNorm(d_model)
        )
        '''
        这段代码定义了一个多层解码器，每个解码器层由两个注意力层和一个前馈神经网络组成。
        
        '''
        # Decoder
        self.decoder = Decoder(
            [
                DecoderLayer(
                    AttentionLayer(Attn(True, factor, attention_dropout=dropout, output_attention=False), 
                                d_model, n_heads, mix=mix),
                    AttentionLayer(FullAttention(False, factor, attention_dropout=dropout, output_attention=False), 
                                d_model, n_heads, mix=False),
                    d_model,
                    d_ff,
                    dropout=dropout,
                    activation=activation,
                )
                for l in range(d_layers)
            ],
            norm_layer=torch.nn.LayerNorm(d_model)
        )
        # self.end_conv1 = nn.Conv1d(in_channels=label_len+out_len, out_channels=out_len, kernel_size=1, bias=True)
        # self.end_conv2 = nn.Conv1d(in_channels=d_model, out_channels=c_out, kernel_size=1, bias=True)

        '''
        self.projection 是一个 nn.Linear 层的实例，它在解码器模块中定义，通常在解码器的前向传播函数中被调用以获得解码器的输出。
        定义了一个线性投影层，它将解码器的输出从维度 d_model 映射到维度 c_out，以获得模型的最终输出。
        这个投影层通常用于将模型的中间表示转化为最终的输出结果，以适应特定的任务。       
        
        self.projection：这是一个线性层（nn.Linear），它将解码器的输出进行线性映射。
        在深度学习中，线性映射是一种常见的操作，它将输入张量的每个元素与权重矩阵相乘，然后加上一个偏置项（bias）。
        
        d_model：表示解码器的输出维度，通常与模型的隐层维度相同。
        
        c_out：表示模型的最终输出维度。这通常对应于模型任务的输出维度。
        例如，在文本生成任务中，c_out 可能是词汇表的大小，表示模型要生成的词汇数量。
        
        bias=True：这表示在全连接层中包含了偏置项。偏置项可以增强模型的非线性，从而提高模型的表达能力。
        '''
        self.projection = nn.Linear(d_model, c_out, bias=True)

    '''
    通过模型的编码器（encoder）、解码器（decoder）和线性投影层（projection）来进行计算。
    
    x_enc 和 x_mark_enc 是编码器的输入序列和位置编码，x_dec 和 x_mark_dec 是解码器的输入序列和位置编码。
    
    enc_self_mask、dec_self_mask 和 dec_enc_mask 分别是编码器的自注意力掩码、解码器的自注意力掩码和解码器与编码器之间的注意力掩码。
    这些掩码用于限制模型在计算注意力时的关注范围，以确保模型不会违反序列性质。
    
    enc_out 是编码器的输出，它通过编码器的嵌入层（enc_embedding）和编码器模块（encoder）计算得到。这一步将输入序列编码为一组表示。
    
    dec_out 是解码器的输出，它通过解码器的嵌入层（dec_embedding）和解码器模块（decoder）计算得到。
    解码器的作用是将编码器的输出转化为最终的目标序列表示。
    
    最后，dec_out 经过线性投影层（projection）映射到模型任务的最终输出维度。 
    x_enc:32,96,5
    x_mark_enc:32,96,5
    x_dec:32,72,5
    x_mark_dec:32,72,5   
    
    enc_out:32,48,512
    dec_out:32,72,512
    '''
    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, 
                enc_self_mask=None, dec_self_mask=None, dec_enc_mask=None):
        #编码器中，对x,position,time，进行综合编码。enc_out形状 (32,96,512)
        enc_out = self.enc_embedding(x_enc, x_mark_enc)

        #10/16 单独把CLOSE列进行编码，后面作为Q
        #10/18  x_enc_Q = x_enc[:,:,0:1]
        # enc_out_Q = self.enc_Q_embedding(x_enc_Q, x_mark_enc)

        # 进行编码器运算.调用encoder.forward()方法
        #10/18 enc_out, attns = self.encoderQKV(enc_out,enc_out_Q,attn_mask=enc_self_mask)
        enc_out, attns = self.encoder(enc_out, attn_mask=enc_self_mask)

        #解码器的编码
        dec_out = self.dec_embedding(x_dec, x_mark_dec)

        #进行解码器运算
        #调用Decoder.forward()方法
        dec_out = self.decoder(dec_out, enc_out, x_mask=dec_self_mask, cross_mask=dec_enc_mask)

        #它将解码器的输出从维度 d_model 映射到维度 c_out，以获得模型的最终输出。
        #dec_out的形状，从(32,72,512)映射到(32,72,5)，恢复原始的数据维度
        dec_out = self.projection(dec_out)
        
        # dec_out = self.end_conv1(dec_out)
        # dec_out = self.end_conv2(dec_out.transpose(2,1)).transpose(1,2)
        if self.output_attention:
            #前面的dec_out中包括48个已知数据和24个预测长度的数据，截取和输出预测长度24个数据
            dec_out1 = dec_out[:,-self.pred_len:,:]

            #9/24 return dec_out[:,-self.pred_len:,:], attns
            return dec_out1, attns
        else:
            return dec_out[:,-self.pred_len:,:] # [B, L, D]


class InformerStack(nn.Module):
    def __init__(self, enc_in, dec_in, c_out, seq_len, label_len, out_len, 
                factor=5, d_model=512, n_heads=8, e_layers=[3,2,1], d_layers=2, d_ff=512, 
                dropout=0.0, attn='prob', embed='fixed', freq='h', activation='gelu',
                output_attention = False, distil=True, mix=True,
                device=torch.device('cuda:0')):
        super(InformerStack, self).__init__()
        self.pred_len = out_len
        self.attn = attn
        self.output_attention = output_attention

        # Encoding
        self.enc_embedding = DataEmbedding(enc_in, d_model, embed, freq, dropout)
        self.dec_embedding = DataEmbedding(dec_in, d_model, embed, freq, dropout)
        # Attention
        Attn = ProbAttention if attn=='prob' else FullAttention
        # Encoder

        inp_lens = list(range(len(e_layers))) # [0,1,2,...] you can customize here
        encoders = [
            #10/17 Encoder(
            Encoder(
                [
                    EncoderLayer(
                        AttentionLayer(Attn(False, factor, attention_dropout=dropout, output_attention=output_attention), 
                                    d_model, n_heads, mix=False),
                        d_model,
                        d_ff,
                        dropout=dropout,
                        activation=activation
                    ) for l in range(el)
                ],
                [
                    ConvLayer(
                        d_model
                    ) for l in range(el-1)
                ] if distil else None,
                norm_layer=torch.nn.LayerNorm(d_model)
            ) for el in e_layers]
        self.encoder = EncoderStack(encoders, inp_lens)
        # Decoder
        self.decoder = Decoder(
            [
                DecoderLayer(
                    AttentionLayer(Attn(True, factor, attention_dropout=dropout, output_attention=False), 
                                d_model, n_heads, mix=mix),
                    AttentionLayer(FullAttention(False, factor, attention_dropout=dropout, output_attention=False), 
                                d_model, n_heads, mix=False),
                    d_model,
                    d_ff,
                    dropout=dropout,
                    activation=activation,
                )
                for l in range(d_layers)
            ],
            norm_layer=torch.nn.LayerNorm(d_model)
        )
        # self.end_conv1 = nn.Conv1d(in_channels=label_len+out_len, out_channels=out_len, kernel_size=1, bias=True)
        # self.end_conv2 = nn.Conv1d(in_channels=d_model, out_channels=c_out, kernel_size=1, bias=True)
        self.projection = nn.Linear(d_model, c_out, bias=True)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, 
                enc_self_mask=None, dec_self_mask=None, dec_enc_mask=None):
        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        enc_out, attns = self.encoder(enc_out, attn_mask=enc_self_mask)

        dec_out = self.dec_embedding(x_dec, x_mark_dec)
        dec_out = self.decoder(dec_out, enc_out, x_mask=dec_self_mask, cross_mask=dec_enc_mask)
        dec_out = self.projection(dec_out)
        
        # dec_out = self.end_conv1(dec_out)
        # dec_out = self.end_conv2(dec_out.transpose(2,1)).transpose(1,2)
        if self.output_attention:
            return dec_out[:,-self.pred_len:,:], attns
        else:
            return dec_out[:,-self.pred_len:,:] # [B, L, D]
