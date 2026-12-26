# Research version derived from Informer2020 (https://github.com/zhouhaoyi/Informer2020).
# This file is part of the modified 2023 research implementation; see LICENSE.
from dataloader.informer_dataloader import Dataset_5minute,Dataset_ETT_minute,Dataset_ETT_hour,Dataset_Pred
from exp.exp_basic import Exp_Basic
from models.model import Informer, InformerStack

from utils.tools import EarlyStopping, adjust_learning_rate
from utils.metrics import metric

import numpy as np

import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader, Subset, random_split
import pandas    as pd

import os
import time
import matplotlib.pyplot as plt
import csv
import datetime
import config
import utils.drawtools as drawtools
import random

import warnings
warnings.filterwarnings('ignore')

# myconfig = config.Config()
# args = myconfig.get_namespace()


class Exp_Informer(Exp_Basic):
    def __init__(self, args):
        #我：这里调用父类Exp_Basic的init函数，该init函数中会调用子类（Exp_Informer）的build_model函数，
        super(Exp_Informer, self).__init__(args)

        #定义保存checkpoint的路径
        if not os.path.exists(self.args.checkpoint_dir):
            os.makedirs(self.args.checkpoint_dir)


    def _build_model(self):
        model_dict = {
            'informer':Informer,
            'informerstack':InformerStack,
        }
        if self.args.model=='informer' or self.args.model=='informerstack':
            e_layers = self.args.e_layers if self.args.model=='informer' else self.args.s_layers

            # 我：这里调用Informer类的初始化函数
            model = model_dict[self.args.model](
                self.args.enc_in,
                self.args.dec_in, 
                self.args.c_out, 
                self.args.seq_len, 
                self.args.label_len,
                self.args.pred_len, 
                self.args.factor,
                self.args.d_model, 
                self.args.n_heads, 
                e_layers, # self.args.e_layers,
                self.args.d_layers, 
                self.args.d_ff,
                self.args.dropout, 
                self.args.attn,
                self.args.embed,
                self.args.freq,
                self.args.activation,
                self.args.output_attention,
                self.args.distil,
                self.args.mix,
                self.device
            ).float()
        
        if self.args.use_multi_gpu and self.args.use_gpu:
            '''我：
            根据参数self.args.use_multi_gpu和self.args.use_gpu的值，判断是否使用多GPU进行模型的并行运算。
            
            如果self.args.use_multi_gpu为True且self.args.use_gpu也为True，则表示要使用多GPU进行模型运算。
            接下来，调用nn.DataParallel函数对模型进行封装，传入模型对象model和device_ids=self.args.device_ids参数。
            其中，self.args.device_ids是一个列表，包含要使用的GPU设备的ID。
            
            nn.DataParallel的作用是将模型并行化到多个GPU上进行计算。它会自动划分数据和模型，
            在每个GPU上进行前向传播和反向传播，并在最后将结果进行合并。
            
            通过使用nn.DataParallel，可以充分利用多个GPU的计算资源，加快模型训练的速度。
            '''
            model = nn.DataParallel(model, device_ids=self.args.device_ids)

        return model

    def _get_data(self, flag):
        args = self.args

        '''暂时不用
        #数据字典里，保存了不同的数据结构，每个都通过一个具体的类来获得数据
        dataclass_dict = {
            'RBL9_VOL2':Dataset_5minute,
            'RBL9_VOL3':Dataset_5minute,
            'RBL9_VOL4':Dataset_5minute,
            'ETTH2':Dataset_5minute,
            #'ETTh2':Dataset_ETT_hour,
            'ETTM2':Dataset_ETT_minute,
        }
        ifm_dataclass = dataclass_dict[self.args.data]
        '''
        ifm_dataclass = Dataset_5minute #10/15
        timeenc = 0 if args.embed!='timeF' else 1

        if flag == 'test':
            shuffle_flag = False; drop_last = True; batch_size = args.batch_size; freq=args.freq
        elif flag=='pred':
            shuffle_flag = False; drop_last = False; batch_size = 1; freq=args.detail_freq
            Data = Dataset_Pred
        else:
            shuffle_flag = True; drop_last = True; batch_size = args.batch_size; freq=args.freq


        #我: self.seq_len=96，label_len=48 ，pred_len=24
        #我：这里开始，调用dat_loader里的Dataset_ETT_hour类的init函数
        ifm_dataset = ifm_dataclass(
            root_path=args.root_path,
            data_path=args.data_path,
            flag=flag,
            size=[args.seq_len, args.label_len, args.pred_len],
            features=args.features,
            target=args.target,
            inverse=args.inverse,
            timeenc=timeenc,
            freq=freq,
            cols = [item.lower() for item in args.needcols] #字符串都改成小写
            #9/23 cols=args.cols
        )

        #调用Dataset_5minute.__len__()
        #10/8 暂不显示 print('flag:',flag, ' dataset原始数据集长度:',len(ifm_dataset))

        '''
        1、这段代码使用 DataLoader 类创建了一个数据加载器（data loader），用于批量加载数据集中的样本。
        data_set：指定要加载的数据集对象。
        batch_size：指定每个批次中的样本数量。
        shuffle：指定是否在每个 epoch 前对数据进行洗牌（随机排序）。这对于确保模型不会被固定的样本顺序所影响非常重要，通常在训练中使用。
        子进程加载（num_workers）：通过指定num_workers参数，可以在多个子进程中并行加载数据，从而加快数据加载速度。这对于处理大型数据集特别有用。
        drop_last：指定当样本数量不能被批次大小batch_size整除时，是否丢弃最后不完整的批次。
        
        这里会调用dataloader.py的__init__()函数来产生data_loader

        然后，可以使用 data_loader 对象进行迭代，以获取每个批次的样本数据。
        例如，可以使用 for 循环来遍历 data_loader，从中依次获取每个批次的样本数据进行处理。
        
        data_loader的返回值，就是ifm_dataset的数据结构，也就是__getitem__()函数的返回值
        for value in enu(dataloader),会返回batch_size的数量
        

        2、len(dataloader) 估计是基于采样器的长度的。

        当 dataset 是 torch.utils.data.IterableDataset 时，它将基于 len(dataset) / batch_size 进行估算，
        并根据 drop_last 进行适当的四舍五入，而不考虑多进程加载配置。
        这代表了 PyTorch 能够提供的最佳猜测，因为 PyTorch 信任用户提供的 dataset 代码能够正确处理多进程加载以避免重复数据。
        
        然而，如果分片导致多个工作进程具有不完整的最后批次，这个估算仍然可能不准确，
        因为（1）原本完整的批次可以被拆分成多个批次，（2）当 drop_last 被设置时，可能会丢弃多于一个批次的样本。
        遗憾的是，通常情况下 PyTorch 无法检测到这种情况。
        
        参见torch.utils.data.DataLoader类中的说明     
        '''
        data_loader = DataLoader(
            ifm_dataset,
            batch_size=batch_size,
            shuffle=shuffle_flag,
            num_workers=args.num_workers,
            drop_last=drop_last)

        return ifm_dataset, data_loader

    def _select_optimizer(self):
        optimizer = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        return optimizer
    
    def _select_criterion(self):
        criterion =  nn.MSELoss()
        return criterion

    '''
    这个函数主要用于在验证集上进行模型验证。
    vali_data：验证集数据。
    vali_loader：验证集数据加载器，用于批量加载验证数据。
    criterion：损失函数，用于计算预测值和真实值之间的损失。
    
    将模型设置为评估模式（eval）。
    初始化总损失列表。
    使用验证数据加载器迭代验证集数据：
    从验证数据加载器中获取一个批次的输入数据和标签数据。
    调用_process_one_batch函数对该批次数据进行处理，得到预测值和真实值。
    使用损失函数计算预测值和真实值之间的损失，并将损失添加到总损失列表中。
    计算总损失的平均值。
    将模型设置回训练模式（train）。
    最后，该函数返回验证集上的平均损失。    
    '''
    #10/4 屏蔽原来的vali()
    '''
    def vali2(self, vali_data, vali_loader, criterion):
        #这里的self.model,是nn.modules.module.Module。
        # self.model.eval()和train()函数，是Module的类，而不是这个文件里的函数
        self.model.eval() #这个代码就是一句函数，return self.train(False)
        total_loss = []
        for i, (batch_x,batch_y,batch_x_mark,batch_y_mark,batch_index) in enumerate(vali_loader):
            pred, true = self._process_one_batch(
                vali_data, batch_x, batch_y, batch_x_mark, batch_y_mark)

            loss = criterion(pred.detach().cpu(), true.detach().cpu())
            total_loss.append(loss)
        total_loss = np.average(total_loss)
        self.model.train()
        return total_loss
    '''

    '''
    10/4 新的vali()函数，减少了验证计算的时间，降低了频率，增加了batch_size，减少了验证集数据
    validate_every，表示每N次epoch，才进行一次。
    vali_data_ratio，是为了减少使用验证集的数据。
    
    返回的total_loss，是一个浮点数
    
    参数 epoch_count=epoch+1，从1开始到train_epochs
    '''
    def vali(self, vali_data, vali_loader, criterion, epoch_count, validate_every, vali_data_ratio):
        #最后一个EPOCH，需要进行VALI计算
        if epoch_count % validate_every != 0 and epoch_count!=self.args.train_epochs:
            return None

        print(f"每{validate_every}次epoch进行一次验证计算， 使用验证集比例:{vali_data_ratio}")

        self.model.eval()
        total_loss = []

        #乘以2，是为了增加批次数据的大小。增加批次大小的原因可以减少数据加载和网络前向传播的次
        vali_loader = DataLoader(vali_data, batch_size=vali_loader.batch_size * 2, shuffle=True)

        #打印vali的循环次数和数据集长度
        vali_steps = len(vali_loader)
        vali_data_len = len(vali_data)
        print(f'vali_loader 的总循环次数 vali_steps={vali_steps}，vali_data数据集的总长度={vali_data_len}')

        #只使用部分验证数据
        part_vali_steps = max(1,int(vali_steps * vali_data_ratio)) #10/8 最低1次
        part_vali_data_len = int(vali_data_len * vali_data_ratio)
        print(f'只使用部分验证数据，比例={vali_data_ratio*100}%。用于验证的循环次数={part_vali_steps},数据集长度={part_vali_data_len}')

        step = 0
        for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, batch_index) in enumerate(vali_loader):
            step += 1
            print(f'VALI验证中.. vali_step:{step}')

            if i >= part_vali_steps:
                break
            pred, true = self._process_one_batch(
                vali_data, batch_x, batch_y, batch_x_mark, batch_y_mark,'vali')

            loss = criterion(pred.detach().cpu(), true.detach().cpu())
            total_loss.append(loss)
        total_loss = np.average(total_loss)
        self.model.train()

        return total_loss



    def train(self, setting):
        #10/7 train_data, train_loader = self._get_data(flag = 'train')

        time_now = time.time()

        #10/4 early_stopping = EarlyStopping(patience=self.args.earlystop_patience, verbose=True)

        optimizer = self._select_optimizer()
        criterion =  self._select_criterion() #用的MSEloss

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        start_epoch = 0

        # 增加一个变量，保存所有epoch下的loss，并区分对应于不同的i，并将这个变量保存为一个数据文件
        all_epoch_train_losses = []
        all_epoch_vali_losses = []

        best_vali_score = None
        early_stop = False

        vali_loss_min = np.Inf
        earlystop_counter = 0

        chk_step = 0
        chk_batch_indexs = []
        chk_train_loss = []
        chk_random_indexs = [] #train_data里已经生成的随机索引数组
        reset_index = True

        #-----------------------10/3 LOAD checkpoint-------------------------
        # LOAD STEP级的断点数据。
        # load_checkpoint 和 load_step_checkpoint 都为TRUE时，优先使用 STEP
        if self.args.load_step_checkpoint == True\
                and os.path.exists(self.args.step_checkpoint_path):

            checkpoint = torch.load(self.args.step_checkpoint_path)

            #读取断点里的各项内容
            self.model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

            #epoch级的数据
            start_epoch = checkpoint['epoch']  # STEP断点里的epoch是还没有训练完成的，所以仍然从这个epoch开始
            all_epoch_train_losses = checkpoint['all_epoch_train_losses']
            all_epoch_vali_losses = checkpoint['all_epoch_vali_losses']

            best_vali_score =  checkpoint['best_vali_score']
            vali_loss_min = checkpoint['vali_loss_min']
            earlystop_counter = checkpoint['earlystop_counter']

            # step级的数据
            chk_step = checkpoint['step']  # 这里不用+1，后面会有STEP+1
            chk_batch_indexs = checkpoint['batch_indexs']
            chk_train_loss = checkpoint['train_loss']
            chk_random_indexs = checkpoint['random_indexs']

            #不是断点数据，不用读取，直接设成false。 STEP级断点，不需要重置索引，还使用原来的索引数据集
            reset_index = False

            print(f"装载STEP级的断点数据，epoch:{start_epoch},step:{chk_step}")

        #LOAD EPOCH级的断点数据
        elif self.args.load_checkpoint==True\
                and os.path.exists(self.args.train_checkpoint_path):
            #读取断点数据结构
            checkpoint = torch.load(self.args.train_checkpoint_path)

            #读取断点里的各项内容
            self.model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

            #epoch级的数据
            start_epoch = checkpoint['epoch']+1  # epoch级的断点文件，epoch是已经训练完成的，所以从+1的epoch开始
            all_epoch_train_losses = checkpoint['all_epoch_train_losses']
            all_epoch_vali_losses = checkpoint['all_epoch_vali_losses']

            best_vali_score =  checkpoint['best_vali_score']
            vali_loss_min = checkpoint['vali_loss_min']
            earlystop_counter = checkpoint['earlystop_counter']

            # 其他step级的数据置零
            chk_step = 0
            chk_batch_indexs = []
            chk_train_loss = []
            chk_random_indexs = []


            print(f"装载EPOCH级的断点数据，start epoch: {start_epoch}")

            if start_epoch>=self.args.train_epochs:
                print(f'训练完成 ，Epoch进行了{start_epoch}次')
                #会自动跳过后面的for epoch 循环


        #读入数据
        train_data, train_loader = self._get_data(flag='train')

        for epoch in range(start_epoch,self.args.train_epochs):
            epoch_count = epoch+1


            self.model.train()
            #获取当前时间（以秒为单位）的时间戳，
            #这个时间只是统计用。LOAD断点后并不准确，也是正常的。
            epoch_time = time.time()

            '''
            1、这里的for循环的次数，每次返回batch_size=32个数据,共有266个批次，len(train_loader)=266
            这里的FOR--enumerate，会调用data_dict中的数据，并调用Dataset_ETT_hour类里的相关函数
            
            2、调用 data_loader/Dataset_5minute 中的__getitem__函数，
            该方法返回了四个值：seq_x、seq_y、seq_x_mark 和 seq_y_mark，
            它们分别代表了一个样本的输入序列、目标序列以及相关的时间标记。
            
            3、每次运行程序，batch_xy 中的数据都是不同的。是从源数据集中，随机挑选产生的。
            并且这些数据是可能有重叠的，不是完全覆盖数据集data_x/y的。
            
            4、返回的batch_begin_index，是一个batch_size大小的tensor结构，不是一个值。
            
            5、torch.utils.data.DataLoader 类在 PyTorch 中用于创建一个可迭代的数据加载器，
            这个数据加载器可以批量加载数据集，并且支持自动批处理、采样、混洗和多线程数据加载等操作。            
            DataLoader 的返回值是一个迭代器，每次迭代返回一个批次的数据。每个批次的数据通常是一个元组，
            具体的返回值取决于你的数据集是如何定义的。   
            也就是说，train_loader的返回值，就是train_data的数据结构，也就是__getitem__()函数的返回值

            例如：
            for batch in data_loader:
                features, labels = batch
                print("Features: ", features)
                print("Labels: ", labels)
                break  # 只打印第一个批次的数据
            '''

            #iter_count中途会被置零,step是一直累加的计数器
            batch_indexs = []
            step = 0
            train_loss = []
            iter_count = 0
            random_indexs = []

            #step_checkpoint_loaded = False

            #如果 chk_batch_indexs 里面有数值，说明是断点里的，
            if len(chk_batch_indexs)>0:

                '''
                # 临时代码。新的列表，用于存放所有元素
                flat_list = []

                # 遍历dataloader中的每个数组
                for array in chk_batch_indexs:
                    # 将数组的元素添加到新的列表
                    flat_list.extend(array.tolist())
            
                # 过滤掉重复值
                batch_indexs = list(set(flat_list))
                '''

                batch_indexs = chk_batch_indexs


                '''10/10 不用去除
                # 从train_data中去除已经训练过的数据
                # 创建 Subset 来排除已经训练的索引
                untrained_indices = list(set(range(len(train_data))) - set(batch_indexs))
                untrained_subset = Subset(train_data, untrained_indices)

                # 创建新的 DataLoader

                tmp_shuffle_flag = True
                tmp_drop_last = True

                train_loader = DataLoader(
                    untrained_subset,
                    batch_size=self.args.batch_size,
                    shuffle=tmp_shuffle_flag,
                    num_workers=self.args.num_workers,
                    drop_last=tmp_drop_last)
                '''

            if len(chk_train_loss)>0:
                train_loss = chk_train_loss

            if chk_step>0:
                step = chk_step

            if len(chk_random_indexs)>0:
                random_indexs = chk_random_indexs



            #更新后的train_data,才能得到准确的train_steps= len_train_data/batch_size
            #train_loader
            len_train_data = len(train_data)#已经除过stride了
            train_steps = len(train_loader) #这里调用的自定义的_len_，已经除过stride了

            #不考虑stride,train_data的数据集长度
            actual_train_data_len= train_data.data_x.shape[0] - self.args.seq_len - self.args.pred_len + 1

            #给train_data 设置一些全局的类变量
            #设置getitem能获得的最大索引，
            train_data.max_data_index = actual_train_data_len-1
            train_data.reset_index = reset_index  #10/10 根据需要，重设不同起点的索引数组，增加随机性
            train_data.random_indexs = random_indexs

            print(f'不考虑stride步长，train_data数据集的实际长度={actual_train_data_len}')
            print(f'train_loader的总循环次数 train_steps={train_steps}，train_data数据集长度={len_train_data},步长={self.args.train_stride}')

            if step<train_steps:
                for i, (batch_x,batch_y,batch_x_mark,batch_y_mark,batch_begin_index) in enumerate(train_loader):
                    #print(f'batch_begin_index的长度{batch_begin_index.shape[0]}')

                    #实际的循环次数，是按照实际的train_data的数据集长度来算的。
                    #考虑到步长间隔因素，这里只能主动控制。
                    # if i > train_steps:
                    #     break


                    # 10/6 保存batch_indexs，LOAD断点数据后，跳过已有的batch_index
                    tmplist = batch_begin_index.squeeze().numpy().tolist()
                    batch_indexs += tmplist
                    #调试用
                    print('batch_begin_index:',tmplist)

                    iter_count +=1
                    step += 1
                    print('训练中...epoch_count:',epoch_count,'   step:',step)

                    '''
                    在训练模型之前，通常需要手动将梯度信息清零，以确保每次迭代更新时不会受到之前迭代中的梯度影响。
                    zero_grad()方法将会将梯度置零。
                    这样做的目的是确保每次训练迭代都从梯度为零的状态开始更新参数。
                    
                    但optimizer 中除了包含梯度信息外，还可能包含一些优化算法中的状态信息、超参数（如学习率）、动量等信息。
                    这些信息对于训练的恢复是很重要的。所以断点时，还是要保存优化器状态，可以使你在中断的地方继续训练，而不是从头开始。
                    '''
                    optimizer.zero_grad()

                    #核心步骤
                    #true是从bantch_y中取出来的一段，长度为pred_len
                    #batch_x的形状 (32,96,5),batch_y的形状(32,72,5)
                    #pred和true的形状都是(32,24,5)

                    train_pred, train_true = self._process_one_batch(
                        train_data, batch_x, batch_y, batch_x_mark, batch_y_mark,'train')

                    loss = criterion(train_pred, train_true) #9/1 根据真实值和预测值，计算损失

                    '''
                    loss.item()是用来获取标量（scalar）值的方法。当你有一个只包含一个元素的张量（tensor）时，你可以使用.item()来获取这个元素的Python值。
                    你会得到一个Python浮点数，表示损失函数的值。这通常用于跟踪和打印训练过程中的损失值。
                    '''
                    train_loss.append(loss.item())

                    '''
                    (i+1) % 100==0：这是一个条件判断，检查是否达到了每100个迭代的倍数。如果条件成立，表示需要输出训练进度信息。
                    打印当前迭代的信息，包括迭代次数（iters）、当前训练的轮次（epoch）、损失值（loss）。使用format方法将这些信息格式化输出。
                    
                    speed = (time.time()-time_now)/iter_count：
                    这一行计算了当前迭代的平均速度，即从上一个时间点到当前时间的时间差除以迭代次数。
                    
                    left_time = speed*((self.args.train_epochs - epoch)*train_steps - i)：
                    这一行计算了估计的剩余训练时间。它使用平均速度（speed）、剩余轮次数（self.args.train_epochs - epoch）、每轮的迭代次数（train_steps）以及当前迭代次数（i）来估算。
                    
                    iter_count = 0 和 time_now = time.time()：
                    这两行代码用于重置迭代计数器和记录当前时间，以便下一组100个迭代重新计算速度和剩余时间。
                    '''
                    if (i+1) % 100==0:
                        print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch_count, loss.item()))
                        speed = (time.time()-time_now)/iter_count
                        left_time = speed*((self.args.train_epochs - epoch_count)*train_steps - i)
                        print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                        iter_count = 0
                        time_now = time.time()

                    #是否启用了混合精度训练（Mixed Precision，通常缩写为AMP)
                    if self.args.use_amp:
                        #wo:如果启用了混合精度训练，使用AMP中的scaler来缩放（scale）损失，并执行反向传播操作。
                        #AMP的主要目的是通过使用较低的数值精度（例如，半精度浮点数）来提高训练速度，但在计算梯度时需要进行缩放。
                        scaler.scale(loss).backward()

                        #使用scaler来执行优化器（optimizer）的参数更新步骤。
                        scaler.step(optimizer)

                        #更新scaler的内部状态，通常在每个训练迭代结束后进行。
                        scaler.update()
                    else:
                        '''
                        1、loss.backward()的主要作用是计算这些梯度。                    
                        在神经网络训练中，目标是最小化损失函数。为了实现这一目标，需要知道如何微调模型的参数，以使损失最小化。
                        计算梯度是指确定损失函数相对于模型参数的变化率。这通常包括计算每个模型参数的偏导数或梯度。
                        梯度通常存储在模型的参数张量的.grad属性中，而不是显式保存在单独的变量中。
                       
                                           
                        2、反向传播操作和计算梯度实际上是相互关联且紧密相关的步骤，通常在深度学习中一起完成。
                        它们不是完全不同的步骤，而是在反向传播过程中一起发生的。 
                        计算梯度是反向传播的一部分，因为在反向传播的过程中，系统会根据链式法则计算每个参数的梯度。
                        
                        反向传播：反向传播是一个算法，用于有效地计算梯度。
                        在反向传播过程中，从损失节点开始，系统会逐层向后传播梯度，以计算每个参数的梯度。
                        这个过程包括链式法则的应用，以确定如何将梯度从一个层传播到下一个层。                    
                        因此，计算梯度是反向传播的一部分，它是反向传播算法中的关键步骤。
                        反向传播不仅涉及到梯度的计算，还包括了将梯度有效传播回模型的权重参数，以便进行参数更新。
                        
                        3、梯度存储：计算的梯度被存储在每个模型参数的.grad属性中。这些梯度用于后续的优化步骤，例如使用梯度下降算法来更新模型参数。
                        
                        4、在反向传播和梯度计算中，loss.grad_fn 是一个用于追踪计算梯度的函数对象。
    
                        在PyTorch中，每个张量都有一个 grad_fn 属性，该属性记录了创建该张量的操作（函数）。
                        当你执行反向传播并调用 backward() 方法时，PyTorch会根据计算图自动计算相对于loss张量的梯度。
                        grad_fn 属性保存了计算图中的操作，它们按顺序连接在一起，形成了整个计算图的链式结构。
                        
                        例如，假设 loss 是通过某个张量运算得到的，那么 loss.grad_fn 就是表示该张量运算的函数对象。
                        通过 loss.grad_fn，可以追溯到计算图中的前一步操作，并通过链式法则计算梯度。
                        
                        5、loss.backward()并不直接改变loss的值，而是通过计算梯度来间接影响loss的值，
                        因为这些梯度被用来更新模型参数，从而在下一次迭代中可能会得到一个更小的loss。
                        '''
                        loss.backward()

                        #我增加的代码
                        print('loss:',loss.item())
                        print()# 9/24 增加一个空行

                        '''使用优化器（optimizer）来更新参数。
                        optimizer.optimizer.step()方法，可以执行一次优化器的参数更新操作。
                        这会根据当前的梯度信息和学习率等设置，对模型的参数进行相应的更新。
                        优化器会根据选择的优化算法（如Adam）自动计算并调整参数的值，以最小化损失函数。
                        
                        optimizer.step()的作用是利用优化器所选取的优化算法（如Adam、SGD等），根据保存在参数张量.grad属性中的梯度信息，对模型的参数进行更新。
                        更新后，优化器会将参数张量的梯度清零，以便下一次迭代计算新的梯度。
                        
                        optimizer.step()并不涉及梯度的存储，它只负责参数的更新，而梯度信息是在loss.backward()的过程中被计算和存储的。
                        '''
                        optimizer.step()


                        #--------------保存STEP级的断点 -----------
                        # 在每N次迭代后保存断点，在最后一个STEP上也保存断点
                        if (self.args.save_step_checkpoint==True and step % self.args.step_checkpoint_freq == 0) \
                                or step>=train_steps:
                            step_checkpoint = {
                                'model_state_dict': self.model.state_dict(),
                                'optimizer_state_dict': optimizer.state_dict(),

                                #step级的需要保存的数据
                                'step': step, #这个step训练完成了
                                'train_loss': train_loss,
                                'batch_indexs': batch_indexs,
                                'random_indexs':train_data.random_indexs,
                                 #不用保存，'reset_index':False,

                                #epoch级的数据，也要保存
                                'epoch': epoch,  # 这个epoch没有训练完成
                                'all_epoch_train_losses': all_epoch_train_losses,
                                'all_epoch_vali_losses': all_epoch_vali_losses,

                                'best_vali_score': best_vali_score,
                                'vali_loss_min': vali_loss_min,
                                'earlystop_counter': earlystop_counter,

                            }

                            torch.save(step_checkpoint, self.args.step_checkpoint_path)
                            print(f"保存STEP级断点数据，epoch_count: {epoch_count},step:{step}")


                        #10/10 重新LOAD断点后，train_loader继续运行的循环次数还是和之前一样，所以要另外进行控制FOR循环的退出
                        if step==train_steps:
                            break

                        #调试用
                        if step>=self.args.max_debug_count:
                            break

                #~for train_loader

            print("耗时统计...  Epoch: {} cost time: {}".format(epoch_count, time.time()-epoch_time))

            avg_train_loss = np.average(train_loss)
            all_epoch_train_losses.append(avg_train_loss)  #10/4 保存当前epoch的平均avg_train_loss，不用保存每一个train_loss
            #all_epoch_train_losses.append(train_loss)

            print(f'本次epoch训练，avg_train_loss={avg_train_loss}')


            #10/10 清空STEP级的数据

             # ---------------计算验证集---------------------
            #todo 增加断点保存和载入

            #超过一定次数，才进行验证计算。
            #计算vali与否并不影响训练模型的梯度计算和参数更新。
            #但只有在计算vali的epoch中，才能进行最佳模型和早停的判断
            if epoch_count >= self.args.vali_begin_epoch:

                vali_time_begin = time.time()

                vali_data, vali_loader = self._get_data(flag='val')
                vali_loss = self.vali(vali_data, vali_loader, criterion,
                                      epoch_count,self.args.validate_every,self.args.vali_data_ratio)

                if vali_loss is not None:
                    print("验证计算结果...epoch_count:{0} | Avg Train Loss: {1:.7f}, Vali Loss: {2:.7f}".format(
                        epoch_count, avg_train_loss, vali_loss))

                    all_epoch_vali_losses.append(vali_loss)

                    #打印一次vali花费的时间
                    print("耗时统计...  Vali of Epoch{}, cost time: {}".format(epoch_count, time.time() - vali_time_begin))


                    # ---------------保存最佳模型，早停 ---------------------
                    # 10/4 这里和源代码不同，不使用负数的vali_loss，而是使用正数。分值越小越好。
                    #10/15 score = vali_loss

                    #再打印一次avg_train_loss，和前面的打印中间，隔了很长的一个vali，可能已经重新LOAD看不到前面的打印信息了。
                    print(f'本次epoch训练，avg_train_loss={avg_train_loss}')
                    print(f'本次vali_loss分值={vali_loss}，之前最佳vali_loss分值={best_vali_score}')

                    #第一次保存最佳模型
                    if best_vali_score is None:
                        best_vali_score = vali_loss
                        torch.save(self.model.state_dict(), self.args.bestmodel_path)
                        vali_loss_min = vali_loss

                    # 如果新的分值，连续多次，比已有的最佳分值要大（或者小的不明显），则停止训练
                    elif vali_loss > best_vali_score*(1-self.args.vali_delta):
                        earlystop_counter += 1
                        if earlystop_counter >= self.args.earlystop_patience:
                            print(f'EarlyStopping counter: {earlystop_counter} 超过阈值 {self.args.earlystop_patience}，无法再减少，处罚早停。')
                            #early_stop = True

                            print(f"Early stopping...epoch{epoch_count}，提前终止训练，跳出epoch")
                            early_stop = True
                            #10/10 break

                    #vali_loss 分值更低，保存最佳模型
                    else:
                        best_vali_score = vali_loss
                        print(f'验证loss值降低，({vali_loss_min:.6f} --> {vali_loss:.6f}).  保存最佳模型 ...')

                        torch.save(self.model.state_dict(), self.args.bestmodel_path)
                        vali_loss_min = vali_loss
                        earlystop_counter = 0 #早停计数器置零，后面可以重新计算连续的不满足条件的次数
                else:
                    #如果没有达到计算验证数据的epoch次数，则每次训练都保存为最佳模型。也没有socre,vali_loss等数据
                    print('直接保存为最佳模型')
                    torch.save(self.model.state_dict(), self.args.bestmodel_path)


            # 这里只能传入一个浮点数，avg train loss,而不能传入整个train_loss列表，否则会报错
            # 9/26 print("Epoch: {0}, Steps: {1} | Avg Train Loss: {2:.7f} Vali Loss: {3:.7f} Vali_Test Loss: {4:.7f}".format(
            #     epoch_count, train_steps, avg_train_loss, vali_loss, valitest_loss))

            # ---------------10/4保存EPOCH级的断点---------------------
            # 保存模型和优化器状态到 checkpoint 文件
            if self.args.save_checkpoint==True and epoch_count % self.args.checkpoint_save_freq == 0:
                checkpoint = {
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),

                    'epoch': epoch,#表示已经训练结束的epoch
                    'all_epoch_train_losses': all_epoch_train_losses,
                    'all_epoch_vali_losses': all_epoch_vali_losses,

                    'best_vali_score': best_vali_score,
                    'vali_loss_min': vali_loss_min,
                    'earlystop_counter': earlystop_counter,

                    # step级的需要保存的数据。由于一个epoch已经训练完成，step级的数据设置成初始值
                    'step': 0,
                    'train_loss': [],
                    'batch_indexs': [],
                    'random_indexs': [],
                }

                torch.save(checkpoint, self.args.train_checkpoint_path)
                print(f"保存EPOCH级的断点数据，epoch_count: {epoch_count}")

            '''调整学习参数
            在一个epoch训练完成后，调整学习率和保存模型参数的操作并没有严格的先后顺序。可以根据实际需求来决定哪一个操作先做。
            
            你可能想要比较不同epoch的模型性能或者进行验证集测试等操作。
            通过先保存模型参数，再调整学习率，你可以确保在调整学习率之前得到并保存当前epoch的模型状态。
            '''
            adjust_learning_rate(optimizer, epoch_count, self.args)
            # lr = optimizer.param_groups[0]['lr']
            # print('学习率:',lr)


            # 9/25 对每个epoch内部产生的loss数据，打印图片
            if (self.args.drawpic_everyepoch_trainloss):
                # 定义保存loss文件的目录路径
                if not os.path.exists(self.args.save_lossdir):
                    os.makedirs(self.args.save_lossdir)

                # train_loss 是一个数组，可以画图。VALI和TEST LOSS 都只是一个数据，不需要画图。
                tmpfilepath = os.path.join(self.args.save_lossdir, f'epoch_{epoch_count}_train_loss.png')
                draw_loss_plot(train_loss, f'Train Loss in Epoch{epoch_count}', tmpfilepath)

                #10/15 每个epoch，也画epoch级的LOSS点状图。否则目前画图在整个流程最后，如果手动中断，则看不到这两个图。
                print('画epoch级的loss点状图...')

                picfilepath1 = self.args.save_lossdir + f'all_epoch{epoch_count}_train_loss.png'
                picfilepath2 = self.args.save_lossdir + f'all_epoch{epoch_count}_vali_loss.png'

                draw_loss_plot(all_epoch_train_losses, f'All Epoch{epoch_count} Train Loss', picfilepath1, point_color='red')
                if all_epoch_vali_losses:
                    draw_loss_plot(all_epoch_vali_losses, f'All Epoch{epoch_count} Vali Loss', picfilepath2, point_color='red')

            # 删除STEP级的断点文件
            if os.path.exists(self.args.step_checkpoint_path):
                os.remove(self.args.step_checkpoint_path)
                print(f'删除STEP级断点文件 {self.args.step_checkpoint_path} deleted.')
            else:
                print(f'没有找到STEP级断点文件 {self.args.step_checkpoint_path}，无法删除。')


            #10/10 最后进行早停判断
            if early_stop:
                break

        #~for epoch

        #载入最佳模型（主要是为后续TEST使用，可以不放在这儿）
        #10/3 屏蔽 self.model.load_state_dict(torch.load(args.bestmodel_path))

        # 保存所有epoch下的loss到一个数据文件
        # 10/4 已经保存在断点里，这个可以训练结束后，补充保存，不需要每次训练结束都保存
        if(self.args.savefile_allepoch_loss):
            # 定义保存loss文件的目录路径
            if not os.path.exists(self.args.save_lossdir):
                os.makedirs(self.args.save_lossdir)

            print('loss数据保存为本地文件...')

            lossdata_filepath1 = self.args.save_lossdir + 'all_epoch_train_losses'
            lossdata_filepath2 = self.args.save_lossdir + 'all_epoch_vali_losses'

            #非空值的判断
            if all_epoch_vali_losses:
                data_to_write2 = [[loss] for loss in all_epoch_vali_losses]
            else:
                data_to_write2 = []

            if(self.args.savefiletype=='csv'):
                with open(lossdata_filepath1+".csv", mode='w', newline='') as file:
                    writer = csv.writer(file, delimiter=',')
                    writer.writerows(all_epoch_train_losses)

                '''
                而writerows()函数期望的是一个可迭代的序列，每个元素都是一个可迭代的对象，例如一个列表或元组。
                如果您要保存一个浮点数值，您可以将其放入一个列表中，然后将该列表放入一个外部列表中，
                例如：
                # 创建包含浮点数值的列表
                all_epoch_vali_losses = [0.37428236, 0.2805579, 0.21004036]
                
                # 将浮点数值列表放入一个外部列表
                data_to_write = [[loss] for loss in all_epoch_vali_losses]
                
                writer.writerows(data_to_write)
                '''
                with open(lossdata_filepath2+".csv", mode='w', newline='') as file:
                    writer = csv.writer(file, delimiter=',')
                    writer.writerows(data_to_write2)

                # lossdata_filepath3 = args.save_lossdir+date_time_str+'_all_epoch_valitest_losses.csv'
                # data_to_write = [[loss] for loss in all_epoch_valitest_losses]
                # with open(lossdata_filepath3, mode='w', newline='') as file:
                #     writer = csv.writer(file, delimiter=',')
                #     writer.writerows(data_to_write)

            else:  # 保存到npy文件，更高效
                np.save(lossdata_filepath1 + ".npy", np.array(all_epoch_train_losses))
                np.save(lossdata_filepath2 + ".npy", np.array(data_to_write2))

        #对所有epoch 的loss数据画图。只在train流程最后才画图。
        if(self.args.drawpic_allepoch_loss):
            # 定义保存loss文件的目录路径
            if not os.path.exists(self.args.save_lossdir):
                os.makedirs(self.args.save_lossdir)

            #画LOSS点状图
            print('画loss点状图...')

            picfilepath1 = self.args.save_lossdir+'all_epoch_train_loss.png'
            picfilepath2 = self.args.save_lossdir + 'all_epoch_vali_loss.png'

            draw_loss_plot(all_epoch_train_losses,'All Epoch Train Loss',picfilepath1,point_color='red')
            if all_epoch_vali_losses:
                draw_loss_plot(all_epoch_vali_losses,'All Epoch Vali Loss',picfilepath2,point_color='red')


        return self.model

    #9/29 增加load 已有的模型
    def test(self, setting,load_bestmodel=False):
        # 获取测试数据集，以及相应的数据加载器 test_loader。
        test_data, test_loader = self._get_data(flag='test')

        #10/19
        criterion =  self._select_criterion() #用的MSEloss

        '''
        #不使用另外的测试数据文件
        if self.args.use_spec_testdata==False:

            #获取测试数据集，以及相应的数据加载器 test_loader。
            test_data, test_loader = self._get_data(flag='test')

        #使用另外的测试数据文件
        else:
            a=1
        '''



        #9/29 LOAD最佳模型
        if load_bestmodel and os.path.exists(self.args.bestmodel_path):
            print('load best model...')
            self.model.load_state_dict(torch.load(self.args.bestmodel_path))

        #如果没有bestmodel，则直接加载checkpoint模型
        elif load_bestmodel and os.path.exists(self.args.train_checkpoint_path):
            print('load model from checkpoint...')

            checkpoint = torch.load(self.args.train_checkpoint_path)
            self.model.load_state_dict(checkpoint['model_state_dict'])

        else:
            print('没有模型可以load，退出。')
            return None,None


        #将模型设置为评估模式，以确保在测试过程中不会影响模型的权重和行为。
        self.model.eval()
        
        preds = []
        trues = []
        pred_times = []
        batch_indexs = []

        total_test_loss = []

        test_steps = len(test_loader)

        #想在测试过程中循环test_loader的一部分数据（例如，10%的数据或N次），并且随机选择这些数据，
        # 定义要循环的次数或占比，例如10%。最少1次
        loop_count = max(1,int(test_steps * self.args.test_dataloder_runtimes))

        # 获取 test_loader 的所有索引
        all_indices = list(range(test_steps))

        '''
        随机选择要循环的数据索引
        
        random.sample(a, b)，如果a=b，那么将返回a中的所有元素，不会有重复或遗漏的元素。
        这是因为在random.sample中，当要选择的样本数量等于序列的长度时，它将返回原始序列的一个副本，顺序可能会重新排列，但不会有重复的元素。
        '''
        selected_indices = random.sample(all_indices, loop_count)

        print (f'test_loader 的总循环次数, test_steps={test_steps}, 数据集总长度={len(test_data)}。选择性运行{loop_count}次')

        '''
        这里的i，代表test_loader的读取轮数，大致等于len(test_data)/batchsize,并取整（取决于droplast）
        每一次iter，读出batch_size个数据，(32,96/72,5)
        batch_y的前48个，就是batch_x的后48个的数值。batch_y的后24个是预测数值
        9/30 增加一个索引返回值 batch_begin_index，对应于batchx在test_data里的开始位置
        返回的 batch_x,batch_y，起点和终点的位置（索引）都不同
        
        这里的for循环次数，每一次产生一个预测值和实际值。从mse分析的角度，需要全部的数据。
        但如果只是查看图片，看预测值和真实值的走势对比，则不需要全部数据。
        可以设置一个参数，少运行几次。
        '''
        #todo 增加断点保存
        step = 0
        for i, (batch_x,batch_y,batch_x_mark,batch_y_mark,batch_begin_index) in enumerate(test_loader):

            if i in selected_indices:
                step += 1
                #？？？ 这里的batch_begin_index 是一个值还是一个数组？
                print(f'test step={step},  batch_begin_index={batch_begin_index}')

                #pred,true:(32,24,5)
                #返回的pred,true,位置索引是一样的。结束位置，都是 batch_begin_index+seq_len+pred_len
                pred, true = self._process_one_batch(
                    test_data, batch_x, batch_y, batch_x_mark, batch_y_mark,'test')

                #10/19 对test也进行损失计算
                loss = criterion(pred.detach().cpu(), true.detach().cpu())
                total_test_loss.append(loss)

                print(f'test loss {i}: {loss}')

                '''
                从张量转成多维数组
                这段代码首先使用 detach() 方法将张量 pred 转换为不需要梯度的张量，然后使用 cpu() 方法将其移到 CPU 上（如果它原本在 GPU 上），
                最后使用 numpy() 方法将其转换为 NumPy 数组。这样可以确保你得到一个不需要梯度的 NumPy 数组。
    
                pred 是模型对一个批次数据的预测结果
                .detach() 方法用于从计算图中分离 pred，这意味着在计算图中不再保留与 pred 相关的梯度信息。
                这是因为在测试阶段，我们通常不需要计算梯度，因此可以使用 .detach() 方法来减少内存使用并提高效率。
                '''
                preds.append(pred.detach().cpu().numpy())
                trues.append(true.detach().cpu().numpy())

                #10/1 保存batch_indexs，为了后面获得trues之前的数据
                batch_indexs.append(batch_begin_index.detach().cpu().numpy())

                #9/30 返回的pred/true，是否带有时间数据
                if(self.args.result_has_times):

                    # test_data.times 是一个包含日期时间数据的 Pandas DataFrame
                    # pred_begin_index 和 pred_end_index 是两个张量，形状为 torch.Size([32])
                    pred_begin_index = batch_begin_index + self.args.seq_len
                    pred_end_index = batch_begin_index + self.args.seq_len + self.args.pred_len


                    # 转成数组
                    pred_begin_index_np = pred_begin_index.numpy()
                    pred_end_index_np = pred_end_index.numpy()

                    # 初始化一个空列表，用于存储32组时间数据
                    pred_times_list = []

                    # 遍历每个索引对，获取对应的时间数据
                    # selected_times_list 现在包含了32组时间数据
                    for begin_idx, end_idx in zip(pred_begin_index_np, pred_end_index_np):
                        tmptimes = test_data.times.iloc[begin_idx:end_idx]

                        #pred_times_list最终是一个32长度的list,每个元素是(24, 1)的df
                        pred_times_list.append(tmptimes)

                    #pred_times 是一个(2,32,24, 1)的数据结构，1、2维是list，3,4维是df
                    pred_times.append(pred_times_list)

                    '''
                    # 将selected_times_list转换为一个形状为(32, 24, 1)的数组，同时转换日期为字符串
                    selected_times_array = np.stack(
                        [df['date'].dt.strftime('%Y-%m-%d %H:%M:%S').values.reshape(24, 1) for df in selected_times_list],
                        axis=0)
    
                    # 将selected_times_array和pred_array拼接成一个形状为(32, 24, 6)的数组
                    pred_array = np.concatenate([selected_times_array, pred_array], axis=2)
                    true_array = np.concatenate([selected_times_array, true_array], axis=2)
                    '''

                #只画少数几张图片，for dataloader 循环只运行N次。 默认100000，一个很大的数字。
                #if step+1>self.args.test_pic_number:
                #    break

            #~if
        #~for
        avg_test_loss = np.average(total_test_loss)
        print('avg_test_loss:', avg_test_loss)

        '''
        preds 和 trues 分别是模型的预测结果和真实目标值，它们目前的形状可能是三维的，具体形状取决于数据加载器和模型的设置。
        通常，这些数据可能具有形状 [批次大小, 序列长度, 特征维度]，
        将 preds 和 trues 转换为NumPy数组，以便更灵活地处理它们。

        使用 .reshape() 方法将 preds 和 trues 重新整理成二维数组。具体形状的计算是根据输入的维度和数据的数量自动完成的。
        最终，preds 和 trues 被重新整理成了二维数组，其中每一行代表一个样本的时间序列数据，便于进行后续的指标计算和结果保存。
        例如，可以使用这些数据计算均方误差（MSE）、均值绝对误差（MAE）等评估指标。

        这里的参数 -1 是一个特殊的占位符，它的作用是根据其他维度的大小自动计算该维度的大小，以确保总的元素数量不变。

        test shape: (2, 32, 24, 5) (2, 32, 24, 5)
        after reshape: (64, 24, 5) (64, 24, 5)
        '''
        preds = np.array(preds)
        trues = np.array(trues)
        batch_indexs = np.array(batch_indexs)
        pred_times = np.array(pred_times) # 空值也可以转换
        # 调试用
        # print('test shape:', preds.shape, trues.shape)

        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
        batch_indexs = batch_indexs.reshape(-1)
        #调试用
        # print('after reshape:', preds.shape, trues.shape)

        if pred_times.size > 0:
            # 9/30 (2, 32, 24, 1) 转成了numpy.datetimes类型
            pred_times = pred_times.reshape(-1, pred_times.shape[-2], pred_times.shape[-1])  # (64, 24, 1)


        #-------- 10/1 test产生的True数据，前面额外增加的数据长度 -----
        prelen = np.abs(self.args.true_prelength)
        if prelen>0:

            # 初始化一个空的列表来存储trues_pre
            trues_pre = []

            # 遍历batch_indexs中的索引
            for i in batch_indexs:
                # 从test_data.data_y中根据索引和self.args.seq_len取出对应的数据
                #10/17 根据args.features 的类型，修改data_y
                if self.args.features == 'MS':
                    feature_data_y = test_data.data_y[:,0:1]
                elif self.args.features == 'S':
                    feature_data_y = test_data.data_y[:,0:1]
                else:  # =='M'
                    feature_data_y = test_data.data_y


                #10/17 data_slice = test_data.data_y[
                data_slice = feature_data_y[
                                 max(i + self.args.seq_len - prelen, 0):
                             i + self.args.seq_len]

                # 将data_slice转换为numpy数组
                data_slice = np.array(data_slice)

                # 将data_slice添加到trues_pre列表中
                trues_pre.append(data_slice)

            # 将trues_pre列表转换为numpy数组
            trues_pre = np.array(trues_pre)

            # 将trues_pre和trues拼接在一起,形状(64,24+true_prelength,5)
            prelen_trues = np.concatenate((trues_pre, trues), axis=1)

            # 打印new_trues的形状
            #print(new_trues.shape)
        else:
            prelen_trues = trues

        # ------- 9/30 根据是否有预测时间，preds和trues上增加日期的列 ------
        if self.args.result_has_times:
            #---- 合并产生新的preds -------
            # pred_times是一个(64, 24, 1)的numpy数组，preds是一个(64, 24, 5)的numpy数组
            # 将pred_times转换为字符串
            pred_times_str = pred_times.squeeze().astype(str)

            # 将preds和pred_times_str拼接成一个(64, 24, 6)的数组
            new_preds = np.concatenate((pred_times_str[:, :, np.newaxis], preds), axis=2)

            #10/7 没用，屏蔽。 test_data.times
            #---- 合并产生新的trues -------
            #如果trues之前需要更长的数据，需要计算获得更长数据对应的时间，并且拼接
            if prelen > 0:
                # 从 test_data.times 中提取所需日期段
                times_range = []
                for i in batch_indexs:
                    #10/10 start_index = batch_indexs[i] + self.args.seq_len - prelen
                    #10/10 end_index = batch_indexs[i] + self.args.seq_len + self.args.pred_len
                    start_index = i + self.args.seq_len - prelen
                    end_index = i + self.args.seq_len + self.args.pred_len
                    tmptimes = test_data.times[start_index:end_index].values.reshape(-1, 1)
                    times_range.append(tmptimes)

                times_range = np.array(times_range)
                times_range_str = times_range.astype(str)

                # 将提取的日期段与 prelen_trues 拼接在一起]
                #axis 参数指定了合并操作在哪个轴上进行。axis=2 表示在第三个维度（即特征维度）上进行合并。
                new_trues = np.concatenate((times_range_str,prelen_trues), axis=2)

            else:
                times_str = pred_times.astype(str)

                new_trues = np.concatenate((times_str, prelen_trues), axis=2)

        else:
            new_preds = preds
            new_trues = prelen_trues

        '''
        保存测试结果：将计算得到的指标（如均方误差、均值绝对误差等）保存到文件中，同时保存模型的预测结果和真实目标值。
        '''
        # result save
        #folder_path = './results/' + setting +'/'
        folder_path = self.args.savedir_testdata
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        #计算误差指标
        mae, mse, rmse, mape, mspe = metric(preds, trues)
        #9/27 print('mse:{}, mae:{}'.format(mse, mae))
        print('mse: {:.5f}, mae: {:.5f}'.format(mse, mae))

        #writer.writerows 需要一个可迭代的对象，例如一个包含多个行的列表。
        #如果您要将这些指标写入 CSV 文件，您需要将它们放入一个列表中，然后将该列表作为一个元素写入文件。
        metrics = [[mae], [mse], [rmse], [mape], [mspe]]

        #--------- 保存到文件 -----------
        #肯定要保存为npy文件，再次读取时方便解析。
        #csv文件要解析多维数据结构，比较麻烦。只做人工观察使用。

        # 局部时间变量，区分不同的图片文件名。只使用时分秒
        #hms_time_str = datetime.datetime.now().strftime("%H%M%S")

        np.save(folder_path+'metrics.npy', np.array(metrics))
        np.save(folder_path+'preds.npy', new_preds)
        np.save(folder_path+'trues.npy', new_trues)
        #np.save(folder_path+hms_time_str+'_trues.npy', new_trues)

        if self.args.test_save_csv:
            
            #------------------ metrics 文件 ------------------
            #with open(folder_path+hms_time_str+'_metrics.csv', mode='w', newline='') as file:
            with open(folder_path+'metrics.csv', mode='w', newline='') as file:
                writer = csv.writer(file, delimiter=',')
                writer.writerows(metrics)

            # ------------------ preds 文件 ------------------
            with open(folder_path+'preds.csv', mode='w', newline='') as file:
                writer = csv.writer(file, delimiter=',')


                # 遍历每个样本
                for array in new_preds:
                    if self.args.result_has_times:
                        # 将每个样本的数据写入CSV文件的一行
                        formatted_row = [f"[{', '.join(map(str, item))}]" for item in array]
                    else:
                        formatted_row = ['[' + ' '.join("{:.6f}".format(item) for item in sublist) + ']' for sublist in
                                         array]

                    writer.writerow(formatted_row)

            
            # ------------------ trues 文件 ------------------
            with open(folder_path+'trues.csv', mode='w', newline='') as file:
                writer = csv.writer(file, delimiter=',')

                # 遍历每个样本
                for array in new_trues:
                    if self.args.result_has_times:
                        # 将每个样本的数据写入CSV文件的一行
                        formatted_row = [f"[{', '.join(map(str, item))}]" for item in array]
                    else:
                        formatted_row = ['[' + ' '.join("{:.6f}".format(item) for item in sublist) + ']' for sublist in
                                         array]

                    writer.writerow(formatted_row)
        # 9/28 把前面更多的原始数据，和trues组装在一起，增加一个数据集，longtrues

        #9/28 增加两个返回值。原来没有
        return new_preds,new_trues


    '''
    定义了一个用于进行预测的函数，根据模型进行预测并保存预测结果。
    这个类和test差不多。增加了一个从checkpoint参数文件 LOAD 模型的功能。
    并且，省略了test中的loss分析功能。
    可以改造成训练完成后，实际使用的入口。
    test()是和训练绑定在一起的，需要调用self.model
    '''
    def predict(self, setting, load_bestmodel=False):
        # 9/28 ‘pred’，使用时可暂时改成test。
        #需要增加informer_dataloader中的Dataset_5minute中的 assert flag，type_map，set_type
        pred_data, pred_loader = self._get_data(flag='pred')
        
        if load_bestmodel:
            # 10/6 path = os.path.join(self.args.checkpoints, setting)
            # best_model_path = path+'/'+'checkpoint.pth'

            self.model.load_state_dict(torch.load(self.args.bestmodel_path))

        self.model.eval()
        
        preds = []
        pred_steps = len(pred_loader)
        print('pred_steps:',pred_steps)

        for i, (batch_x,batch_y,batch_x_mark,batch_y_mark,batch_index) in enumerate(pred_loader):
            pred, true = self._process_one_batch(
                pred_data, batch_x, batch_y, batch_x_mark, batch_y_mark,'pred')
            preds.append(pred.detach().cpu().numpy())

        preds = np.array(preds)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        
        # result save
        #10/6 folder_path = './results/' + setting +'/'
        if not os.path.exists(self.args.savedir_preddata):
            os.makedirs(self.args.savedir_preddata)

        if not os.path.exists(self.args.savedir_predpic):
            os.makedirs(self.args.savedir_predpic)

        np.save(self.args.savedir_preddata+'real_prediction.npy', preds)
        
        return

    #104 增加一个type参数，用于区分不同来源的调用，train,vali,test
    def _process_one_batch(self, dataset_object, batch_x, batch_y, batch_x_mark, batch_y_mark,process_type):
        #print('_process_one_batch...')
        batch_x = batch_x.float().to(self.device)
        batch_y = batch_y.float()

        batch_x_mark = batch_x_mark.float().to(self.device)
        batch_y_mark = batch_y_mark.float().to(self.device)

        # decoder input
        # dec_inp:(32,24,5)
        #构造一个全零的数据结构，第二维是预测的长度
        if self.args.padding==0:
            #我：dec_inp的形状与batch_y相同，pred_len表示预测的时间步数，24
            #最终，dec_inp被填充为全零的张量，用作解码器的输入。形状(32,24,5)

            dec_inp = torch.zeros([batch_y.shape[0], self.args.pred_len, batch_y.shape[-1]]).float()
        elif self.args.padding==1:
            dec_inp = torch.ones([batch_y.shape[0], self.args.pred_len, batch_y.shape[-1]]).float()

        #通过torch.cat函数，首先从batch_y中取出前self.args.label_len个时间步的数据（即48），即batch_y[:,:self.args.label_len,:]，
        # 然后将其与dec_inp拼接在一起。拼接时，保持维度dim=1不变。
        #第二维开始，前面48个是原来的batch_y的值，后面24个是0
        #处理过后，dec_inp:(32,72,5),
        #dec_inp就是解码器中运算的长度
        dec_inp = torch.cat([batch_y[:,:self.args.label_len,:], dec_inp], dim=1).float().to(self.device)

        # 核心步骤，编码器运算，解码器运算
        # encoder - decoder
        #在这里的model()函数，调用model.py文件，Informer类中的forward
        #outputs (32,24,5)
        if self.args.use_amp:
            with torch.cuda.amp.autocast():
                if self.args.output_attention:
                    #outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                    outputs,attns = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
        else:
            if self.args.output_attention:
                # outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                outputs,attns = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
            else:
                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

        #我：根据self.args.inverse参数的值，判断是否需要进行逆变换。
        #逆变换是可选的，并不是所有情况下都需要进行逆变换操作。具体是否需要逆变换取决于实际需求和数据处理的方式。
        #逆变换的具体方式取决于进行了哪些预处理或特征转换操作。例如，如果在训练模型之前对数据进行了标准化（即减去均值并除以标准差），则逆变换就是将模型的输出结果乘以标准差，并加上均值，从而还原到原始的数据尺度。
        #总之，逆变换是一种重要的操作，用于将模型输出结果从转换后的形式恢复到原始数据的表示形式，以便进一步分析和解释。
        if self.args.inverse:
            outputs = dataset_object.inverse_transform(outputs)

        #选择了最后self.args.pred_len列（通常是时间序列中的未来时间步数）以及f_dim列之后的所有列。作为true输出
        # 这种切片操作可以用于选择特定的时间步和特征列。
        '''
        对于一个形状为 (32, 24, 5) 的张量：
        
        对于MS类型，[:, -10:, -1:] 表示选择所有的行，从倒数第 10 列开始到最后一列（仅选择最后一列），并保留所有的深度维度。结果将是一个形状为 (32, 10, 1) 的张量。
        
        对于S或M类型，[:, -10:, 0:] 表示选择所有的行，从倒数第 10 列开始直到最后一列，并保留从第一个深度维度到最后一个深度维度的所有元素。结果将是一个形状为 (32, 10, 5) 的张量。
        
        这里要注意，fdim=-1，是因为示例ETTH2数据文件中，预测值OT是最后一列。如果是CLOSE，在第一列，所以需要设成0:1
        '''

        #10/16 f_dim = -1 if self.args.features=='MS' else 0
        # batch_y = batch_y[:,-self.args.pred_len:,f_dim:].to(self.device)
        if self.args.features=='MS':
            batch_y = batch_y[:, -self.args.pred_len:, 0:1].to(self.device)
        elif  self.args.features=='S':
            batch_y = batch_y[:, -self.args.pred_len:, 0:1].to(self.device)
        else: # =='M'
            batch_y = batch_y[:, -self.args.pred_len:, 0:].to(self.device)

        #10/4 attn画热力图
        attnindex = len(attns)
        for i in range(attnindex):
            attn = attns[i]  # 获取对应序号的 attn
            drawtools.drawAttn(attn, i, self.args.attn_pic_type,process_type)


        return outputs, batch_y

def draw_loss_plot(loss_data, title,filepath,point_color='blue'):
    plt.figure()
    plt.plot(loss_data, marker='o', linestyle='-',color=point_color)
    plt.xlabel('Iteration')
    plt.ylabel('Loss')
    plt.title(title)
    # file_name = f'{date_time_str}_epoch_{epoch_count}_{plot_type.lower()}_loss.png'
    #plt.savefig(os.path.join(save_lossdir, file_name))
    plt.savefig(filepath)
    plt.close()

