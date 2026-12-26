# Research version derived from Informer2020 (https://github.com/zhouhaoyi/Informer2020).
# This file is part of the modified 2023 research implementation; see LICENSE.
import torch
import torch.nn as nn
import torch.nn.functional as F

import math

class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEmbedding, self).__init__()
        # Compute the positional encodings once in log space.
        #pe形状(5000,512)
        pe = torch.zeros(max_len, d_model).float()
        pe.require_grad = False

        #创建了一个从 0 到 max_len-1 的张量 position
        position = torch.arange(0, max_len).float().unsqueeze(1)

        #创建了一个从 0 到 d_model-1 的张量 div_term
        #div_term 中的每个元素都乘以 -(math.log(10000.0) / d_model)，并取指数运算，得到形状为 (d_model/2,) 的张量
        div_term = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp()

        #将 position 与 div_term 相乘得到形状为 (max_len, d_model/2) 的张量，
        # 并分别对偶数索引和奇数索引上的元素应用正弦函数和余弦函数，得到位置编码的值
        # 0::2 表示选择列索引从0开始，步长为2的列。这意味着它选择了所有偶数列的数据。

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        #将位置编码的张量扩展为形状为 (1, max_len, d_model) (1,5000,512)
        pe = pe.unsqueeze(0)

        '''
        self.register_buffer('pe', pe) 的作用是将一个张量 pe 注册为模型的缓冲区（buffer），
        以便在模型的训练和推断过程中共享和保持其状态。
        这是在PyTorch中常见的操作，通常用于存储模型的固定参数、模型状态或其他需要持久保存的信息。
        
        具体作用包括：       
        持久性存储: 通过注册为缓冲区，张量 pe 的数据在模型的生命周期内都将保持不变。这对于一些不需要训练的参数或状态非常有用，例如位置编码（Positional Encoding）等。      
        GPU/CPU迁移: 注册为缓冲区的张量会自动与模型一起移动到GPU（如果可用）或CPU上，从而使其在不同设备上的使用更加灵活。        
        保存和加载: 当您保存模型时，注册为缓冲区的张量也会被保存。这意味着在后续的模型加载中，您可以轻松地恢复张量的状态。       
        共享状态: 注册为缓冲区的张量可以在模型的不同组件之间共享，例如在前向传播和反向传播过程中使用。        
        '''
        self.register_buffer('pe', pe)

    def forward(self, x):

        '''
        forward 方法用于将位置编码应用到输入张量 x 上。它返回位置编码的子集，具体地就是 self.pe 中的前 x.size(1) 个位置编码。
        这是因为输入张量 x 的形状是 (batch_size, seq_len, d_model)，其中 seq_len 表示序列的实际长度，可能小于等于 max_len。
        因此，只需要使用与序列长度相同数量的位置编码。

        x.size(1) 是指输入张量 x 的第二个维度的大小。在 PyTorch 中，张量的维度从 0 开始索引，因此第一个维度的大小为 x.size(0)，第二个维度的大小为 x.size(1)。
        对于一个形状为 (batch_size, seq_len, d_model) 的张量 x，那么 x.size(1) 就是该张量中序列的长度，表示为 seq_len。
        '''

        #9/23 return self.pe[:, :x.size(1)]

        '''newx形状(1,96,512)
        前面 pe.unsqueeze(0)的时候，张量扩展为形状为 (1, max_len, d_model) (1,5000,512)
        这里把第二个维度，改成seq_len,
        '''
        newx = self.pe[:, :x.size(1)]
        return newx
class TokenEmbedding(nn.Module):
    def __init__(self, c_in, d_model):
        #我：c_in：表示输入的通道数，通常用于表示输入数据的特征维度。
        #d_model：表示输出嵌入的维度，也就是希望将输入数据嵌入到多少维度的向量中。
        super(TokenEmbedding, self).__init__()

        #我：根据PyTorch的版本不同，选择不同的填充值。这是因为在PyTorch 1.5.0之后，padding参数的默认行为发生了变化。
        padding = 1 if torch.__version__>='1.5.0' else 2

        '''我
        创建一个一维卷积层（nn.Conv1d），用于将输入数据进行卷积操作。这个卷积层有以下参数：

        in_channels：输入通道数，即输入数据的特征维度。
        out_channels：输出通道数，即嵌入后的特征维度。
        kernel_size：卷积核的大小，这里是3。
        padding：填充大小，以确保卷积操作的输出与输入具有相同的长度。
        padding_mode：填充模式，这里使用了'circular'模式，表示循环填充。
        '''
        self.tokenConv = nn.Conv1d(in_channels=c_in, out_channels=d_model, 
                                    kernel_size=3, padding=padding, padding_mode='circular')

        '''
        通过for m in self.modules():可以遍历模型中的所有模块，包括当前模块本身和它的子模块。        
        
        if isinstance(m, nn.Conv1d):：在循环中，检查当前模块是否是nn.Conv1d类型的卷积层。可以筛选出所有的卷积层。
        
        如果当前模块是卷积层，对于每个卷积层，使用nn.init.kaiming_normal_()函数对其权重参数进行初始化。
        kaiming_normal_是一种初始化方法，用于按照指定的方式初始化参数。该方法根据fan_in的方式计算标准差，并采用ReLU的非线性激活函数。

        综上所述，这段代码的作用是对模型中的所有卷积层进行初始化操作，使用kaiming_normal_方法初始化卷积层的权重参数，以便更好地适应网络训练的需要。
        '''
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight,mode='fan_in',nonlinearity='leaky_relu')

    def forward(self, x):
        '''
        x.permute(0, 2, 1)：在前向传播方法中，首先对输入张量 x 进行维度变换，
        将维度从 (batch_size, sequence_length, input_dim) 变换为 (batch_size, input_dim, sequence_length)，
        这是因为卷积层要求输入的通道维度必须位于第二个位置。

        self.tokenConv(x.permute(0, 2, 1))：对变换后的输入进行一维卷积操作，将卷积核应用于输入序列的不同位置，以提取特征信息。
        卷积操作会生成一个新的张量。

        .transpose(1, 2)：在卷积完成后，通过 .transpose 操作将张量的维度进行交换，
        将卷积后的特征维度移动到第二个位置，以保持与输入序列的兼容性。

        总之，这段代码对输入张量 x 进行了维度交换、卷积操作和维度交换的组合处理。

        permute 和 transpose 在维度操作上有一些区别。permute 可以用于任意维度的重新排列，而 transpose 只能交换两个维度的顺序。

        x的形状(32,96,5)
        newx的形状(32,96,512)
        '''
        newx = self.tokenConv(x.permute(0, 2, 1)).transpose(1,2)
        return newx

class FixedEmbedding(nn.Module):
    def __init__(self, c_in, d_model):
        super(FixedEmbedding, self).__init__()

        #创建一个大小为 (c_in, d_model) 的全零张量作为位置嵌入的初始权重矩阵。
        w = torch.zeros(c_in, d_model).float()

        #将权重张量的requires_grad属性设置为False，这意味着这些权重是固定的，不需要在训练过程中更新。
        w.require_grad = False

        #创建一个表示位置信息的张量，其值从0到c_in-1，并将其维度变换为 (c_in, 1)。
        position = torch.arange(0, c_in).float().unsqueeze(1)

        #计算一个用于嵌入位置信息的分频项，这个操作会生成一个大小为d_model的张量，以确保位置嵌入中不同位置的值是不同的。
        div_term = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp()

        w[:, 0::2] = torch.sin(position * div_term)
        w[:, 1::2] = torch.cos(position * div_term)

        #创建一个标准的PyTorch嵌入层，它将原始的位置索引映射为指定维度的向量。
        self.emb = nn.Embedding(c_in, d_model)

        #将之前创建的权重张量w作为嵌入层的权重，并将其设置为不需要梯度更新。
        self.emb.weight = nn.Parameter(w, requires_grad=False)

    def forward(self, x):

        #detach() 是PyTorch中的一个方法，用于将张量从计算图中分离出来。分离后的张量不再与梯度计算相关联，
        # 也就是说，它不会参与模型的反向传播计算。
        # 这意味着在训练过程中，这些嵌入向量将保持固定，不会根据损失函数的梯度进行更新。

        #9/23 return self.emb(x).detach()
        newx = self.emb(x).detach()
        return newx


'''我：
TemporalEmbedding和TimeFeatureEmbedding是两个用于时间嵌入的神经网络模块，它们有一些区别。

输入方式:
TemporalEmbedding接受一个具有多个时间维度的输入张量x，例如包含年、月、日、时、分等信息的时间戳数据。
在前向传播过程中，TemporalEmbedding会对不同的时间维度进行分别的嵌入操作，并将结果相加返回。

TimeFeatureEmbedding接受一个表示单个时间特征的输入张量x，例如小时、分钟、星期几等。
在前向传播过程中，TimeFeatureEmbedding使用线性映射（nn.Linear）将输入映射为指定维度的嵌入向量。

嵌入方式:
TemporalEmbedding根据设定的嵌入类型和时间频率，可以选择固定嵌入（FixedEmbedding）或一般的嵌入（nn.Embedding）。根据时间维度的不同，分别初始化相应的嵌入层进行嵌入操作。
TimeFeatureEmbedding使用简单的线性映射（nn.Linear）进行嵌入操作，将输入维度映射为指定输出维度的嵌入向量。

维度处理:
TemporalEmbedding对于每个时间维度都使用了不同的嵌入层进行处理，并将各个维度的嵌入结果相加。
因此，最终的嵌入向量是在所有时间维度上进行累加得到的。

TimeFeatureEmbedding只针对单个时间特征进行线性映射，得到的嵌入向量仅包含该时间特征的信息。

嵌入方式：TemporalEmbedding通过多个嵌入矩阵来处理不同的时间频率，每个嵌入矩阵负责处理一个特定的频率。
而TimeFeatureEmbedding只有一个嵌入矩阵，用于处理所有的时间频率。

总体而言，TemporalEmbedding适用于处理多个时间维度的数据，可以进行不同时间尺度的嵌入操作，并将结果相加。
TimeFeatureEmbedding适用于处理单个时间特征的数据，通过简单的线性映射进行嵌入。选择使用哪种方式取决于具体的应用场景和任务需求。
'''
#这段代码是一个用于时间嵌入的神经网络模块。它接受一个输入张量x，并根据不同的时间维度对其进行嵌入操作，最后将各个维度的嵌入结果相加返回。
#总的来说，这个类用于处理时间序列数据，将时间信息（小时、星期几、日期、月份和分钟）转换为嵌入向量，
class TemporalEmbedding(nn.Module):
    def __init__(self, d_model, embed_type='fixed', freq='h'):
        super(TemporalEmbedding, self).__init__()

        minute_size = 4; hour_size = 24
        weekday_size = 7; day_size = 32; month_size = 13

        #我：固定嵌入是预先定义好的静态嵌入向量，不参与模型训练过程中的参数更新。也就是说，固定嵌入的值在训练过程中保持不变。
        # 而一般的嵌入（nn.Embedding）是一种可学习的嵌入方式，嵌入向量会根据模型的反向传播过程进行参数更新，以使其能够更好地适应任务的要求。
        Embed = FixedEmbedding if embed_type=='fixed' else nn.Embedding

        '''
        如果 freq 是 't'，则定义一个分钟嵌入层 (self.minute_embed)。
        定义一个小时嵌入层 (self.hour_embed)。
        定义一个星期几嵌入层 (self.weekday_embed)。
        #定义一个日期嵌入层 (self.day_embed)。
        定义一个月份嵌入层 (self.month_embed)。
        '''
        if freq=='t':
            self.minute_embed = Embed(minute_size, d_model)
        self.hour_embed = Embed(hour_size, d_model)
        self.weekday_embed = Embed(weekday_size, d_model)
        self.day_embed = Embed(day_size, d_model)
        self.month_embed = Embed(month_size, d_model)
    
    def forward(self, x):
        x = x.long()
        
        minute_x = self.minute_embed(x[:,:,4]) if hasattr(self, 'minute_embed') else 0.
        hour_x = self.hour_embed(x[:,:,3])
        weekday_x = self.weekday_embed(x[:,:,2])
        day_x = self.day_embed(x[:,:,1])
        month_x = self.month_embed(x[:,:,0])
        
        return hour_x + weekday_x + day_x + month_x + minute_x



class TimeFeatureEmbedding(nn.Module):
    def __init__(self, d_model, embed_type='timeF', freq='h'):
        super(TimeFeatureEmbedding, self).__init__()

        '''
        这段代码中的freq_map是一个字典，用于将时间频率（'h', 't', 's'等）映射到相应的输入维度。
        根据给定的频率freq，从freq_map中获取相应的输入维度d_inp。        
        例如，如果freq为'h'，则对应的输入维度d_inp为4；如果freq为'm'或'a'，则对应的输入维度d_inp为1。其他频率对应的输入维度依次类推。       
        
        接下来，使用nn.Linear创建一个线性层，该线性层将输入维度设置为d_inp，输出维度设置为d_model。
        这样，在前向传播过程中，输入张量x将通过这个线性层进行映射，从而得到指定输出维度的嵌入结果。
        
        总结起来，这段代码的作用是根据给定的时间频率 freq，获取对应的输入维度，然后使用线性层进行映射，将输入维度映射为指定输出维度 d_model 的嵌入向量。
        '''
        freq_map = {'h':4, 't':5, 's':6, 'm':1, 'a':1, 'w':2, 'd':3, 'b':3}
        d_inp = freq_map[freq]

        #我：创建一个线性层（Linear Layer），这个层将输入维度d_inp映射到输出维度d_model。
        # 这个线性层实际上是在进行特征嵌入的操作。
        '''
        当我们需要将时间特征进行嵌入，在某个任务中，我们希望将小时（小时的取值范围为0-23）这个时间特征映射为一个具有更高维度的嵌入向量。        
        假设我们要将小时特征映射到一个6维的嵌入向量空间。根据代码中的freq_map，小时对应的输入维度为4（即把小时映射为一个长度为4的向量）。

        freq = 'h'
        d_model = 6
        
        # 根据频率获取输入维度
        d_inp = freq_map[freq]
        
        # 使用线性层进行映射
        embed = nn.Linear(d_inp, d_model)
        
        # 假设输入是小时特征为12
        x = torch.tensor([12])
        
        # 进行嵌入操作
        embedded_x = embed(x)
        
        print(embedded_x)
        输出结果会是一个6维的嵌入向量，例如：
        
        tensor([ 0.1022, -0.2463,  0.7145,  0.5982, -0.4509, -0.2181],
               grad_fn=<AddmmBackward>)
               
        通过线性层的映射，输入的小时特征12被转换为一个6维的嵌入向量。这个嵌入向量可以用于后续的模型训练和预测，从而更好地利用时间特征的信息。通过调整d_model的大小，我们可以控制嵌入向量的维度，以适应不同的任务需求。        
        '''

        self.embed = nn.Linear(d_inp, d_model)
    
    def forward(self, x):
        return self.embed(x)

class DataEmbedding(nn.Module):
    # wo：c_in：输入数据的特征维度。
    def __init__(self, c_in, d_model, embed_type='fixed', freq='h', dropout=0.1):
        super(DataEmbedding, self).__init__()

        self.value_embedding = TokenEmbedding(c_in=c_in, d_model=d_model)
        self.position_embedding = PositionalEmbedding(d_model=d_model)
        self.temporal_embedding = TemporalEmbedding(d_model=d_model, embed_type=embed_type, freq=freq) if embed_type!='timeF' else TimeFeatureEmbedding(d_model=d_model, embed_type=embed_type, freq=freq)

        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, x_mark):
        #9/23 x = self.value_embedding(x) + self.position_embedding(x) + self.temporal_embedding(x_mark)
        #self.dropout(x)

        #这里把x,xmark，的第三个维度，都转成d_model/512
        x1 = self.value_embedding(x)
        x2 = self.position_embedding(x)
        x3 = self.temporal_embedding(x_mark)
        newx = x1 + x2 + x3

        return self.dropout(newx)