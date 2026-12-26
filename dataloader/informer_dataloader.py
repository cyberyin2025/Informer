# Research version derived from Informer2020 (https://github.com/zhouhaoyi/Informer2020).
# This file is part of the modified 2023 research implementation; see LICENSE.
import os
import numpy as np
import pandas as pd

import torch
from torch.utils.data import Dataset, DataLoader
# from sklearn.preprocessing import StandardScaler

from utils.tools import StandardScaler
from utils.timefeatures import time_features
import utils.datetools as datetools
import config
import random

import warnings
warnings.filterwarnings('ignore')

myconfig = config.Config()
args = myconfig.get_namespace()

class Dataset_5minute(Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path=' ',
                 target='OT', scale=True, inverse=False, timeenc=0, freq='5t', cols=None):
        # size [seq_len, label_len, pred_len]
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]

        # init
        #10/8
        self.flag = flag

        #set_type 用来分割数据，形成不同的训练、验证、测试数据集。
        # pred，理论上不应该在这里。这里只适合使用test

        #10/6 assert flag in ['train', 'val','test']
        #10/6 type_map = {'train': 0, 'val': 1, 'test': 2}
        assert flag in ['train', 'val', 'test','pred']
        type_map = {'train': 0, 'val': 1, 'test': 2, 'pred': 2}
        self.set_type = type_map[flag]


        self.features = features
        self.target = target
        self.scale = scale
        self.inverse = inverse
        self.timeenc = timeenc
        self.freq = freq

        self.root_path = root_path
        self.data_path = data_path
        self.cols = cols

        #9/23 调试用
        self.tmpcount1 = 0
        #self.tmpcount2 = 0
        #10/7
        #self.skip_indexs=[]

        #10/8 只用于train
        self.exist_indexs = []
        self.max_data_index = 9999999
        self.random_indexs = []
        self.reset_index = True #10/10 每一个epoch，重设不同起点的索引数组，增加随机性

        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path, self.data_path))

        df_raw.columns = [col.strip().lower() for col in df_raw.columns]
        # 或者重新赋值列名
        # data.columns = ['time', 'open', 'high', 'low', 'close', 'volume']

        print('数据文件所有的列:', df_raw.columns)
        print('用到的列:',self.cols)

        df_raw = df_raw.dropna(axis=0, how='any')  # todo sort_index()
        #调试用 print(df_raw.head(10))

        #todo 可能需要根据源数据进行加工，计算一些指标，作为基础训练数据
        df = df_raw[self.cols]

        '''9/22 屏蔽这段代码
        目前的代码的缺点是，border1s,border2s里的长度是固定的，不能动态的适应不同长度的数据集。

        border1s = [0, 12 * 30 * 24 * 4 - self.seq_len, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4 - self.seq_len]
        border2s = [12 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 8 * 30 * 24 * 4]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]
        '''

        #根据不同的type_map，获得不同的起点，分割一个数据集，从而获得训练、验证、测试等不同的数据集。
        total_len = len(df)
        #10/8 train_ratio, val_ratio, test_ratio = 0.6, 0.2, 0.2  # 设置训练、验证和测试集的比例为3:1:1
        # 设置训练、验证和测试集的比例
        train_ratio, val_ratio, test_ratio = args.train_ratio,args.val_ratio, args.test_ratio

        border1s = [0, int(total_len * train_ratio), int(total_len * (train_ratio + val_ratio))]
        border2s = [int(total_len * train_ratio), int(total_len * (train_ratio + val_ratio)), total_len]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]
        #print('border2s:', border2s[0])

        #df_data 已经去除了源数据里，时间的列，只保留了其他维度
        if self.features == 'M' or self.features == 'MS':
            cols_data = df.columns[1:]
            df_data = df[cols_data]
        elif self.features == 'S':
            df_data = df[[self.target]]

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]

            '''
            fit()方法接受一个二维数组作为输入，并根据训练数据计算出适合的缩放/归一化参数。
            这些参数通常包括均值、标准差、最小值、最大值等，具体取决于缩放/归一化的方法。
            
            通过调用fit()方法，self.scaler对象会对训练数据进行分析和统计，然后计算出适当的参数。
            这些参数可以用于后续对测试数据或新数据进行缩放/归一化操作，以保持与训练数据一致的数据范围和统计特征。
            
            需要注意的是，fit()方法只应该在训练阶段使用，在对训练数据进行拟合之后，
            才能使用transform()方法对测试数据或新数据进行缩放转换。这样可以确保使用相同的缩放/归一化参数进行一致的数据处理。            
            '''
            self.scaler.fit(train_data.values)

            '''
            接下来，使用已经拟合好的缩放器对象self.scaler，调用transform(df_data.values)方法将待处理数据df_data.values进行缩放/归一化转换。转换后的数据存储在data变量中。
            
            整个代码段的作用是将df_data.values中的数据根据之前拟合好的缩放/归一化参数进行转换，
            使得数据的数值范围与训练数据一致。这样做的目的通常是为了使测试数据或新数据能够与训练数据处于同一尺度，
            以便更好地进行模型预测或其他数据分析任务。  
            
            data里的数据，都是归一化后的数据，和源数据不同了。          
            '''
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        #数据文件里，日期名称必须是date. time_features的代码里，固定需要date
        '''wo:
        通过调用 time_features() 函数，生成了一个名为 data_stamp 的时间特征。
        这段代码的目的是基于时间戳数据（'date' 列）创建一系列时间特征。
        这些特征可能包括年份、季节、月份、星期几、小时等，具体特征的生成方式取决于 time_features() 函数的实现逻辑和规则。
        shape=(600,5),600是训练集的数据长度，5是根据5个时间周期特征产生的向量。
        [MinuteOfHour(), HourOfDay(), DayOfWeek(), DayOfMonth(), DayOfYear()],
        
        ??time_features()函数，似乎没有对秒进行建模，当timeenc=1的时候
        '''
        df_stamp = df[['date']][border1:border2]
        #10/6 df_stamp['date'] = pd.to_datetime(df_stamp.date, format='%Y/%m/%d-%H:%M')
        #10/6 根据不同的日期格式，进行转换
        df_stamp['date'] = datetools.convert_to_datetime(df_stamp.date)

        data_stamp = time_features(df_stamp, timeenc=self.timeenc, freq=self.freq)

        #data_x,都是scaler处理后的，新的数据，和源数据不同了。
        self.data_x = data[border1:border2]

        # data_y，如果逆转换（意味着最终需要原始数据），则还是从原始数组里读取。
        # 如果不逆向转换，data_y就等同于data_x，可以使用scaler处理后的归一化数据。
        # data_y最终作为true数据返回，
        if self.inverse:
            self.data_y = df_data.values[border1:border2]
        else:
            self.data_y = data[border1:border2]


        self.data_stamp = data_stamp

        #9/30 增加一个全局日期变量
        self.times = df_stamp

    '''
    这里的index是随机产生和传入的。每次运行程序，index都是不同的
    所以，每次返回的数据，s_begin,s_end...seq_x, seq_y，都是不同的。
    
    在exp_informer程序中，运行for i, (batch_x,batch_y,batch_x_mark,batch_y_mark) in enumerate(train_loader)的时候，        
    会调用dataloader类中的_get_iterator函数，
    然后陆续调用_SingleProcessDataLoaderIter，_DatasetKind 类中的create_fetcher()函数，
    _MapDatasetFetcher类中的def fetch(self, possibly_batched_index)函数，
    _MapDatasetFetcher类中的def _get_data(self, possibly_batched_index)函数，
    
    '''
    def __getitem__(self, index):


        #10/7 如果index已经在skip_index中，说明已经读取过、训练过。跳过，下一个。
        '''
        if index in self.skip_indexs:
            self.tmpcount2 +=1
            print(f'重复index,tmpcount1={self.tmpcount1},tmpcount2={self.tmpcount2}')
            empty_array = np.empty((0, 0))
            return empty_array,empty_array,empty_array,empty_array,None
        '''
        # 调试用
        # self.tmpcount2 = self.tmpcount2+1
        # print('getitem count=', self.tmpcount2,' index=',index)

        # 调试用
        # print('index=',index,' self.seq_len=',self.seq_len,' self.label_len=',self.label_len,' self.pred_len=',self.pred_len)


        #10/8 增加一个步长的检验机制。新的index，和已经产生过的任何一个index，间隔在STEP之内。最大和最小的边缘除外
        #当步长等于1的时候，不用检测。
        if args.train_stride>1 and self.flag=='train':
            # 10/8 重新设成一个随机值
            #index = random.randint(0, self.max_datalength)

            #10/9 第一次的时候，从0到stride-1，任何一个点为开始点，每次增加stride，产生一个数组。
            #后续从这个数组中随机选择，作为index
            #好处是，可以保证以步长来遍历所有的数据。
            if self.random_indexs==[] and self.reset_index==True:
                self.random_indexs = []

                start_points = list(range(args.train_stride))  # 从0到stride-1的开始点列表
                start = random.choice(start_points)  # 随机选择一个起点

                current_index = start
                while current_index <= self.max_data_index:
                    self.random_indexs.append(current_index)
                    current_index += args.train_stride

                self.reset_index = False
                #调试用
                print('根据步长，产生的新的数据集索引: ',self.random_indexs)

            #从random_indexs 里，随机取得一个数值
            index = random.choice(self.random_indexs)

            self.exist_indexs.append(index)

            #已经使用过的index，从random_array中删除。这样，下一次再获得index，肯定就不会重复了
            self.random_indexs.remove(index)

            '''
            while True:

                # 检查新的index是否在STEP之内
                if any(abs(idx - index) < args.train_stride for idx in self.exist_indexs):
                    original_index = index

                    # 如果在STEP之内，可以+1，或者直接+STEP，确保间隔
                    index += args.train_stride

                    #如果超出这两个边界，则设成一个其他的随机值
                    if index < 0 or index > self.max_datalength:
                        index = random.randint(0, self.max_datalength)

                    continue
 


                # 如果没有问题，就添加新的index到列表中
                self.exist_indexs.append(index)
                break
               '''
            # 序列开始索引
        s_begin = index
        # 序列结束索引
        s_end = s_begin + self.seq_len
        # 标签开始索引
        r_begin = s_end - self.label_len
        # 标签结束索引
        r_end = r_begin + self.label_len + self.pred_len

        #9/23 调试用
        # print(s_begin, s_end, r_begin, r_end);

        #seq_x的长度是seq_len，96
        #seq_y的长度是label+pred，48+24=72
        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]

        '''10/1 这是原始代码。
        if self.inverse:
            seq_y = np.concatenate(
                [self.data_x[r_begin:r_begin + self.label_len], self.data_y[r_begin + self.label_len:r_end]], 0)
        else:
            seq_y = self.data_y[r_begin:r_end]
        '''
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]


        # print('max_datalength=',self.max_datalength,'  r_begin,end,shape[0]:',r_begin, r_end,seq_y.shape[0])
        #if seq_y.shape[0]==159:
        #    print('seq_y.shape[0]==159')

        #9/30增加一个索引的返回值，s_begin，
        #返回的seq_x,seq_y，起点和终点的位置（索引）都不同
        return seq_x, seq_y, seq_x_mark, seq_y_mark,s_begin

    def __len__(self):
        #因为整个dataset数据集里，每一次getitem，都要读取seqlen+pred_len长度的数据（label_len包含在其中）
        #所以，有效读取的item次数，不可能是整个数据集的数据个数len(data_x)，而是要扣减掉一个seqlen+pred_len的长度

        #10/8 return len(self.data_x) - self.seq_len - self.pred_len + 1
        #考虑步长间隔，
        if self.flag=='train':
            stride =args.train_stride
        else:
            stride = 1

        data_len = int((len(self.data_x) - self.seq_len - self.pred_len + 1)/stride)

        return  data_len

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)



class Dataset_ETT_hour(Dataset):
    def __init__(self, root_path, flag='train', size=None, 
                 features='S', data_path='ETTh1.csv', 
                 target='OT', scale=True, inverse=False, timeenc=0, freq='h', cols=None):
        # size [seq_len, label_len, pred_len]
        # info
        if size == None:
            self.seq_len = 24*4*4
            self.label_len = 24*4
            self.pred_len = 24*4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train':0, 'val':1, 'test':2}
        self.set_type = type_map[flag]
        
        self.features = features
        self.target = target
        self.scale = scale
        self.inverse = inverse
        self.timeenc = timeenc
        self.freq = freq
        
        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))

        border1s = [0, 12*30*24 - self.seq_len, 12*30*24+4*30*24 - self.seq_len]#我：[0, 8544, 11424]
        border2s = [12*30*24, 12*30*24+4*30*24, 12*30*24+8*30*24]#我：[8640, 11520, 14400]
        border1 = border1s[self.set_type]#我：0
        border2 = border2s[self.set_type]#我：8640
        
        if self.features=='M' or self.features=='MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features=='S':
            df_data = df_raw[[self.target]]

        if self.scale:
            #wo:通过切片操作从 df_data 数据框中选取了部分数据作为训练数据集，
            train_data = df_data[border1s[0]:border2s[0]]

            #wo:使用 fit() 方法对训练数据集 train_data 进行拟合操作，以计算出均值和标准差等统计信息，并将其保存在 self.scaler 中，用于后续的数据转换。
            self.scaler.fit(train_data.values)

            #wo:使用 transform() 方法将整个数据集 df_data 进行转换操作。
            # transform() 方法根据之前拟合的统计信息，对数据集进行标准化处理，返回转换后的结果，赋值给变量 data。
            # 这样，整个数据集就被缩放成具有相似尺度和分布的形式。
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        '''wo:
        通过调用 time_features() 函数，生成了一个名为 data_stamp 的时间特征。
        这段代码的目的是基于时间戳数据（'date' 列）创建一系列时间特征。
        这些特征可能包括年份、季节、月份、星期几、小时等，具体特征的生成方式取决于 time_features() 函数的实现逻辑和规则。
        '''
        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        data_stamp = time_features(df_stamp, timeenc=self.timeenc, freq=self.freq)

        self.data_x = data[border1:border2]
        #a=len(self)
        if self.inverse:
            self.data_y = df_data.values[border1:border2]
        else:
            self.data_y = data[border1:border2]
        self.data_stamp = data_stamp

    '''
    dataset.py的源码里，规定了必须改写这个函数
    class Dataset(Generic[T_co]):    
        All datasets that represent a map from keys to data samples should subclass
        it. All subclasses should overwrite :meth:`__getitem__`, supporting fetching a
        data sample for a given key.    
        
    s_begin 和 s_end 分别表示要获取的输入序列的起始和结束位置，它们是由输入索引 index 决定的。
    
    r_begin 和 r_end 分别表示要获取的目标序列的起始和结束位置，它们是根据 s_end 和数据集的标签长度（self.label_len）以及预测长度（self.pred_len）计算得出的。
    
    seq_x 是输入序列数据，它是从 s_begin 到 s_end 的数据片段。
    
    seq_y 是目标序列数据，它是从 r_begin 到 r_end 的数据片段。
    如果设置了 self.inverse 为 True，则 seq_y 是一个合并了一部分输入数据和一部分目标数据的序列。
    
    seq_x_mark 和 seq_y_mark 分别是输入序列和目标序列的标记信息，这里是时间戳。
    
    最后，该方法返回了四个值：seq_x、seq_y、seq_x_mark 和 seq_y_mark，
    它们分别代表了一个样本的输入序列、目标序列以及相关的标记信息。
    这个方法通常用于数据集类中，以便在训练过程中从数据集中获取样本。        
     '''
    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len 
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        if self.inverse:
            seq_y = np.concatenate([self.data_x[r_begin:r_begin+self.label_len], self.data_y[r_begin+self.label_len:r_end]], 0)
        else:
            seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    #
    def __len__(self):
        return len(self.data_x) - self.seq_len- self.pred_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)

class Dataset_ETT_minute(Dataset):
    def __init__(self, root_path, flag='train', size=None, 
                 features='S', data_path='ETTm1.csv', 
                 target='OT', scale=True, inverse=False, timeenc=0, freq='t', cols=None):
        # size [seq_len, label_len, pred_len]
        # info
        if size == None:
            self.seq_len = 24*4*4
            self.label_len = 24*4
            self.pred_len = 24*4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train':0, 'val':1, 'test':2}
        self.set_type = type_map[flag]
        
        self.features = features
        self.target = target
        self.scale = scale
        self.inverse = inverse
        self.timeenc = timeenc
        self.freq = freq
        
        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))

        border1s = [0, 12*30*24*4 - self.seq_len, 12*30*24*4+4*30*24*4 - self.seq_len]
        border2s = [12*30*24*4, 12*30*24*4+4*30*24*4, 12*30*24*4+8*30*24*4]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]
        
        if self.features=='M' or self.features=='MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features=='S':
            df_data = df_raw[[self.target]]

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values
            
        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        data_stamp = time_features(df_stamp, timeenc=self.timeenc, freq=self.freq)
        
        self.data_x = data[border1:border2]
        if self.inverse:
            self.data_y = df_data.values[border1:border2]
        else:
            self.data_y = data[border1:border2]
        self.data_stamp = data_stamp
    
    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        if self.inverse:
            seq_y = np.concatenate([self.data_x[r_begin:r_begin+self.label_len], self.data_y[r_begin+self.label_len:r_end]], 0)
        else:
            seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark
    
    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class Dataset_Custom(Dataset):
    def __init__(self, root_path, flag='train', size=None, 
                 features='S', data_path='ETTh1.csv', 
                 target='OT', scale=True, inverse=False, timeenc=0, freq='h', cols=None):
        # size [seq_len, label_len, pred_len]
        # info
        if size == None:
            self.seq_len = 24*4*4
            self.label_len = 24*4
            self.pred_len = 24*4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train':0, 'val':1, 'test':2}
        self.set_type = type_map[flag]
        
        self.features = features
        self.target = target
        self.scale = scale
        self.inverse = inverse
        self.timeenc = timeenc
        self.freq = freq
        self.cols=cols
        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))
        '''
        df_raw.columns: ['date', ...(other features), target feature]
        '''
        # cols = list(df_raw.columns); 
        if self.cols:
            cols=self.cols.copy()
            cols.remove(self.target)
        else:
            cols = list(df_raw.columns); cols.remove(self.target); cols.remove('date')
        df_raw = df_raw[['date']+cols+[self.target]]

        num_train = int(len(df_raw)*0.7)
        num_test = int(len(df_raw)*0.2)
        num_vali = len(df_raw) - num_train - num_test
        border1s = [0, num_train-self.seq_len, len(df_raw)-num_test-self.seq_len]
        border2s = [num_train, num_train+num_vali, len(df_raw)]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]
        
        if self.features=='M' or self.features=='MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features=='S':
            df_data = df_raw[[self.target]]

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values
            
        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        data_stamp = time_features(df_stamp, timeenc=self.timeenc, freq=self.freq)

        self.data_x = data[border1:border2]
        if self.inverse:
            self.data_y = df_data.values[border1:border2]
        else:
            self.data_y = data[border1:border2]
        self.data_stamp = data_stamp
    
    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len 
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        if self.inverse:
            seq_y = np.concatenate([self.data_x[r_begin:r_begin+self.label_len], self.data_y[r_begin+self.label_len:r_end]], 0)
        else:
            seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark
    
    def __len__(self):
        return len(self.data_x) - self.seq_len- self.pred_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)

class Dataset_Pred(Dataset):
    def __init__(self, root_path, flag='pred', size=None, 
                 features='S', data_path='ETTh1.csv', 
                 target='OT', scale=True, inverse=False, timeenc=0, freq='15min', cols=None):
        # size [seq_len, label_len, pred_len]
        # info
        if size == None:
            self.seq_len = 24*4*4
            self.label_len = 24*4
            self.pred_len = 24*4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['pred']
        
        self.features = features
        self.target = target
        self.scale = scale
        self.inverse = inverse
        self.timeenc = timeenc
        self.freq = freq
        self.cols=cols
        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))
        '''
        df_raw.columns: ['date', ...(other features), target feature]
        '''
        if self.cols:
            cols=self.cols.copy()
            cols.remove(self.target)
        else:
            cols = list(df_raw.columns); cols.remove(self.target); cols.remove('date')
        df_raw = df_raw[['date']+cols+[self.target]]
        
        border1 = len(df_raw)-self.seq_len
        border2 = len(df_raw)
        
        if self.features=='M' or self.features=='MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features=='S':
            df_data = df_raw[[self.target]]

        if self.scale:
            self.scaler.fit(df_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values
            
        tmp_stamp = df_raw[['date']][border1:border2]
        tmp_stamp['date'] = pd.to_datetime(tmp_stamp.date)
        pred_dates = pd.date_range(tmp_stamp.date.values[-1], periods=self.pred_len+1, freq=self.freq)
        
        df_stamp = pd.DataFrame(columns = ['date'])
        df_stamp.date = list(tmp_stamp.date.values) + list(pred_dates[1:])
        data_stamp = time_features(df_stamp, timeenc=self.timeenc, freq=self.freq[-1:])

        self.data_x = data[border1:border2]
        if self.inverse:
            self.data_y = df_data.values[border1:border2]
        else:
            self.data_y = data[border1:border2]
        self.data_stamp = data_stamp
    
    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        if self.inverse:
            seq_y = self.data_x[r_begin:r_begin+self.label_len]
        else:
            seq_y = self.data_y[r_begin:r_begin+self.label_len]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark
    
    def __len__(self):
        return len(self.data_x) - self.seq_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)
