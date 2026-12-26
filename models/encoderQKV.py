# Research version derived from Informer2020 (https://github.com/zhouhaoyi/Informer2020).
# This file is part of the modified 2023 research implementation; see LICENSE.
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import os
# import datetime
# import numpy as np
import utils.drawtools as drawtools
import config

myconfig = config.Config()
args = myconfig.get_namespace()

class ConvLayer(nn.Module):
    def __init__(self, c_in):
        super(ConvLayer, self).__init__()
        padding = 1 if torch.__version__>='1.5.0' else 2

        '''
        使用 PyTorch 中的 nn.Conv1d 创建一个一维卷积层。

        in_channels：输入通道数，即输入张量的通道数。
        out_channels：输出通道数，即卷积层的滤波器数量，也是输出张量的通道数。
        kernel_size：卷积核的大小，这里设置为3，表示卷积核的宽度为3。
        padding：填充的数量，用于控制卷积后输出张量的长度。这里似乎是根据变量 padding 的值来决定的。
        padding_mode：填充模式，这里设置为 'circular'，表示采用循环填充模式。
        
        这个卷积层的作用是对输入数据进行一维卷积操作，使用大小为3的卷积核，产生一个输出张量。
        padding 参数的值根据 padding 变量的设置来控制，以控制输出张量的长度。
        '''
        self.downConv = nn.Conv1d(in_channels=c_in,
                                  out_channels=c_in,
                                  kernel_size=3,
                                  padding=padding,
                                  padding_mode='circular')

        #一维的批归一化层，用于对输入进行批次标准化。
        # 它有一个参数 c_in，它表示输入数据的通道数（或特征数），该层将对每个通道的数据进行标准化，以使其具有零均值和单位方差。
        self.norm = nn.BatchNorm1d(c_in)

        #这是 ELU（Exponential Linear Unit）激活函数，用于在神经网络的每个单元上引入非线性。ELU 是一种常用的激活函数，可以处理梯度消失问题，
        self.activation = nn.ELU()

        '''
        这是一维最大池化层，用于对输入进行最大池化操作。池化操作有助于减小特征图的尺寸，同时保留最显著的特征。
        kernel_size 参数表示池化窗口的大小，stride 表示步幅，padding 表示填充的数量，以控制输出特征图的大小。
        
        滑动池化窗口：池化窗口从输入数据的左侧开始滑动，并按照步幅的设置在输入数据上移动。在每个位置，窗口会覆盖一组输入元素。

        选择最大值：在每个窗口位置，池化层会选择窗口内的最大值作为输出。这意味着输出的每个元素都是输入窗口内的最大值。
        '''
        self.maxPool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

    def forward(self, x):
        #当前x:(32,96,512)
        x = self.downConv(x.permute(0, 2, 1))
        #permute之后，x:(32,512,96)

        x = self.norm(x)
        x = self.activation(x)

        x = self.maxPool(x)
        # maxpools之后，x的形状变为:(32,512,48)

        x = x.transpose(1,2)
        # transpose之后，x:(32,48,512)

        return x

'''
1、转置操作用于改变张量的维度顺序，可以将张量的各个维度进行重新排列。
在这里，-1 和 1 是转置操作的参数，表示将 y 张量的最后一维和第一维进行交换。
假设 y 张量的形状为 (batch_size, dim1, dim2)，其中 dim1 是第一维的大小，dim2 是最后一维的大小。
通过执行 y.transpose(-1, 1) 操作，会得到一个新的张量，其形状为 (batch_size, dim2, dim1)，

2、conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
这行代码定义了一个一维卷积层对象conv1。
in_channels 表示输入张量的通道数，即输入张量的最后一维的大小。在这里，d_model表示输入张量的通道数。
out_channels 表示输出张量的通道数，即卷积操作后得到的特征图的数量。
kernel_size 表示卷积核的尺寸，即滑动窗口的大小。
通过这个一维卷积层，可以对输入张量进行一维卷积操作，并生成具有 out_channels 个特征图的输出张量。

3、dropout是一种常用的正则化技术，旨在减少过拟合。它通过在训练过程中随机将部分神经元的输出置为0来达到这个目的。
具体而言，self.dropout(new_x)会将new_x中的某些元素（即神经元的输出）以一定概率置为0，并按比例调整剩余元素的值。
通过应用dropout，模型的容量被减小，强制模型学习到多个独立的特征表示，并减少了神经元之间的过度依赖。
这有助于提高模型的泛化能力，并减少对训练数据的过拟合。

4、self.norm1 = nn.LayerNorm(d_model) 是一个用于进行层归一化（Layer Normalization）的操作。d_model 表示输入特征的维度。
该层归一化操作会对输入进行标准化处理，使得每个样本的特征维度具有相同的均值和方差。

具体来说，对于形状为 (batch_size, seq_length, d_model) 的输入张量，层归一化会在特征维度 d_model 上进行归一化操作。使得每个特征维度的均值为0，方差为1。
(例如，对一个（32,24,512）的输入数据，进行层归一化。
对某一个(i,j,:)来说，其512个特征维度，进行了归一化计算，具有相同的均值和方差。
但是对(i+1,J+1,:)来说，归一化后，又有不同的均值和方差。)

nn.LayerNorm接受一个参数，这个参数是需要进行归一化的特征的数量，也就是输入数据的最后一个维度的大小。
所以，当你创建一个nn.LayerNorm层时，你需要指定输入数据的最后一个维度的大小，而不是选择一个特定的维度进行归一化。

你不能创建一个nn.LayerNorm(seq_len)层来对seq_len这个维度进行归一化，因为这个维度不是输入数据的最后一个维度。

因此，当你创建一个nn.LayerNorm层时，你需要知道你的输入数据的形状，以便正确地指定需要进行归一化的特征的数量。

层归一化的主要优点之一是它在处理变长序列时是可移植的，因为它对每个样本和特征维度进行归一化，而不依赖于批次大小。
这使得层归一化在处理自注意力机制等需要对不同位置进行建模的模型时非常有效。

如果需要对输入数据的不同维度进行归一化，可以使用批归一化（Batch Normalization）或逐通道归一化（Channel-wise Normalization）这样的方法。

5、
'''

#编码器中的注意力计算
class EncoderLayer(nn.Module):
    def __init__(self, attention, d_model, d_ff=None, dropout=0.1, activation="relu"):
        super(EncoderLayer, self).__init__()
        d_ff = d_ff or 4*d_model
        self.attention = attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x, q,attn_mask=None):
        # x [B, L, D]
        # x = x + self.dropout(self.attention(
        #     x, x, x,
        #     attn_mask = attn_mask
        # ))
        #调用attn.AttentionLayer.forward方法
        new_x, attn = self.attention(
            q, x, x,
            attn_mask = attn_mask
        )
        x = x + self.dropout(new_x)

        '''
        整体而言，这个处理流程通过两个一维卷积层 self.conv1 和 self.conv2 对输入张量 y 进行特征变换和重建，
        以提取和保留关键的特征信息，并进行正则化处理。这样有助于增强模型的表达能力和泛化能力。
        
        首先，通过 self.conv1 对输入张量 y 进行一维卷积操作，将其转换到一个具有更高维度的特征空间。
        通过卷积操作，可以提取输入张量中的局部特征，并对它们进行非线性变换。
        self.conv1 的输出形状是 (batch_size, d_ff, seq_len)，其中 d_ff 是输出张量的通道数，seq_len 是序列长度。

        接下来，对经过 self.conv1 处理的输出张量应用激活函数和 dropout 操作，以引入非线性特性并减少过拟合。
        这样，我们得到一个经过特征变换和正则化的中间结果。
        
        最后，通过 self.conv2 对中间结果进行反向的一维卷积操作，将其从特征空间中重新映射回原始的 d_model 维度。
        这个操作称为特征重建，旨在保留重要的特征信息，同时降低冗余和噪声。
        '''
        y = x = self.norm1(x)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1,1))))
        y = self.dropout(self.conv2(y).transpose(-1,1))

        return self.norm2(x+y), attn

class EncoderQKV(nn.Module):
    def __init__(self, attn_layers, conv_layers=None, norm_layer=None):
        super(EncoderQKV, self).__init__()
        self.attn_layers = nn.ModuleList(attn_layers)
        self.conv_layers = nn.ModuleList(conv_layers) if conv_layers is not None else None
        self.norm = norm_layer

    def forward(self, x, q,attn_mask=None):
        # x [B, L, D] ,(32,96,512)
        attns = []
        if self.conv_layers is not None:
            '''
            self.attn_layers 包含两个 EncoderLayer 对象，而 self.conv_layers 包含一个 ConvLayer 对象。
            当你尝试使用 zip(self.attn_layers, self.conv_layers) 时，Python 会尝试将这两个列表中的元素进行配对。
            然而，由于 self.conv_layers 只有一个元素，而 self.attn_layers 有两个元素，所以只有第一个 EncoderLayer 会被配对到 ConvLayer，第二个 EncoderLayer 将不会被配对。
            
            如果你的意图是将每个 EncoderLayer 都与 ConvLayer 配对，那么你可能需要修改你的代码以复制或重复使用 ConvLayer。           
            如果你的意图是将每个 EncoderLayer 分别与一个 ConvLayer 配对，那么你需要确保 self.conv_layers 包含与 self.attn_layers 相同数量的 ConvLayer 对象。            
            '''
            for attn_layer, conv_layer in zip(self.attn_layers, self.conv_layers):
                '''进行一次注意力计算。
                attn_layer 是self.attn_layers中的一层，
                self.attn_layers等结构，是在Encoder类的init中定义的
                Encoder类的具体设置，是在model.py中的self.encoder = Encoder中定义的

                '''
                # x的形状一直是(32,96,512),这一步产生的attn的形状(32,8,96,96)
                #调用EncoderLayer中的forward
                x, attn = attn_layer(x, q,attn_mask=attn_mask)

                #进行一次卷积计算.
                #由于在ConvLayer里进行了池化处理，因此处理之后，x的形状从(32,96,512) 变成了(32,48,512)
                x = conv_layer(x)
                q2 = conv_layer(q) #10/17 降低维度的数值

                #保存注意力权重。
                attns.append(attn)

                #attn保存到文件中
                #saveAttn(attn)

                #9/24 画出这个attn
                # drawtools.drawAttn(attn,args.attn_pic_type)

            #由于attn_layers和conv_layers的数量不匹配，所以再对最后一个注意力层，进行一次注意力计算，并保存注意力
            #这里调用 EncoderLayer 类
            x, attn = self.attn_layers[-1](x,q2, attn_mask=attn_mask)

            # drawtools.drawAttn(attn, args.attn_pic_type)

            # 保存注意力权重。这一部attn的形状(32,8,48,48)
            attns.append(attn)
        else:
            for attn_layer in self.attn_layers:
                x, attn = attn_layer(x, attn_mask=attn_mask)
                attns.append(attn)

        if self.norm is not None:
            x = self.norm(x)

        '''10/4 屏蔽，调试再用
        #10/3 attn画热力图
        attnindex = len(attns)
        for i in range(attnindex):
            attn = attns[i]  # 获取对应序号的 attn
            drawtools.drawAttn(attn, i, args.attn_pic_type)
        '''
        return x, attns

class EncoderStack(nn.Module):
    def __init__(self, encoders, inp_lens):
        super(EncoderStack, self).__init__()
        self.encoders = nn.ModuleList(encoders)
        self.inp_lens = inp_lens

    def forward(self, x, attn_mask=None):
        # x [B, L, D]
        x_stack = []; attns = []
        for i_len, encoder in zip(self.inp_lens, self.encoders):
            inp_len = x.shape[1]//(2**i_len)
            x_s, attn = encoder(x[:, -inp_len:, :])
            x_stack.append(x_s); attns.append(attn)
        x_stack = torch.cat(x_stack, -2)
        
        return x_stack, attns




#画出attn的热力图，每个维度一张图
def drawAttn2(attn):
    '''
    attn_mean = torch.mean(attn[0], axis=0)

    plt.figure(figsize=(10, 10))
    plt.imshow(attn_mean.detach().numpy(), cmap='hot', interpolation='nearest')
    plt.colorbar()
    plt.show()
    '''


    # Assuming `attn` is the attention weight tensor
    attn_means = [torch.mean(attn[i], axis=0) for i in range(4)]

    for i, attn_mean in enumerate(attn_means):
        plt.figure(figsize=(10, 10))
        plt.imshow(attn_mean.detach().numpy(), cmap='hot', interpolation='nearest')
        plt.colorbar()

        # Save the figure to a file
        # 定义保存文件的目录路径
        save_dir = "pic/train/encoder/"

        # 确保目录存在，如果不存在则创建它
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)

        save_path = save_dir+"attn_mean_"
        plt.savefig(f'{save_path}{i}.png')
        plt.close()

    # Save the figure to a file
    # plt.savefig(f'attn_{training_step}_{batch_idx}.png')
    # plt.close()

#保存attn到文件中
def saveAttn(attn):
    import csv

    # 定义保存文件的路径
    file_dir = "processdata/train/encoder/"
    file_name = "attn_weights.csv"
    file_path = file_dir + file_name

    # 确保目录存在，如果不存在则创建它
    if not os.path.exists(file_dir):
        os.makedirs(file_dir)

    # 打开文件并将注意力权重写入CSV文件
    with open(file_path, 'w', newline='') as file:
        writer = csv.writer(file)
        # for row in attn:
        #     writer.writerow(row)
        for matrix_3d in attn:
            for matrix_2d in matrix_3d:
                writer.writerow(matrix_2d)
