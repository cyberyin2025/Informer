# Research version derived from Informer2020 (https://github.com/zhouhaoyi/Informer2020).
# This file is part of the modified 2023 research implementation; see LICENSE.
import torch
from argparse import Namespace
import datetime
import os
import pandas as pd
import csv

class Config:
    def __init__(self):

        #设定一个全局的当前时间，保存文件名的路径里用到
        current_datetime = datetime.datetime.now()
        self.date_time_str = current_datetime.strftime("%m%d_%H%M")




        #-------- 数据类参数 ---------------
        commodity = 'RBL9'
        granu = '5m'

        # 配置参数构成文件名的时候，使用这个变量。用以识别不同的训练和测试参数。不一定是文件名，更像是一个对应的模型名称。
        # data的内容，都用大写
        #self.data = 'ETTH2'
        # self.data = 'ETTH2_OT'

        #self.data ='RBL9_VOL2'
        #self.data = 'RBL9_cmmse'
        #self.data = 'RBL9_cmcma'
        #self.data = 'RBL9_VOL4'
        #self.data = 'RBL9_fcrate_ma'
        self.data = 'RBL9_cm12'
        #根据不同的名称，设置起止日期。默认是一个很长的数据区间，表示使用全部数据。
        self.train_startdate, self.train_enddate = '2001-01-01','2024-12-31'

        date_mapping = {
            'ETTH2':'2016-07-01,2018-06-26',
            'ETTH2_OT':'2016-07-01,2018-06-26',
            'RBL9_VOL4': '2023-09-01,2023-10-31',
            'RBL9_cmcma':'2021-09-01,2023-05-31',
            'RBL9_fcrate_ma':'2021-09-01,2023-05-31',
            'RBL9_cm_cmgap':'2021-09-01,2023-05-31',
            'RBL9_cm12': '2021-09-14,2023-05-31',

        }

        # 如果mapping里存在对应的值，则返回拆分的日期。否则日期就使用默认的空值
        date_range = date_mapping.get(self.data, '')
        if date_range!='':
            self.train_startdate, self.train_enddate = date_range.split(',')

        print("train的起止日期：", self.train_startdate,self.train_enddate)


        # 如果字典中不存在，则从数据文件中获得起止日期
        #else:
            #     df = pd.read_csv(self.data_path)
            #
            #     # 提取日期范围
            #     self.train_startdate = df.iloc[0, 0]  # 第一行第一列
            #     self.train_enddate = df.iloc[-1, 0]  # 最后一行第一列
            #
            #     print("开始日期：", self.train_startdate)
            #     print("结束日期：", self.train_enddate)


        #self.root_path = 'data/kline/test2/'
        #subdir = 'test2'

        default_root_path = 'data/kline/'
        rootpath_mapping = {
            'RBL9_cmcma':'data/kline/test2/',
            'RBL9_fcrate_ma':'data/kline/test2/',
            'RBL9_cm_cmgap':'data/kline/test2/',
            'RBL9_cm12':'data/kline/test2/',

        }
        self.root_path = rootpath_mapping.get(self.data, '')
        #如果字典里没有设置，则使用默认的路径
        if self.root_path=='':
            self.root_path = default_root_path


        # 获得文件名（不包括目录）
        # 有前缀是标准模式。但不是每个数据文件都要使用这个前缀。有的测试的时候可以直接使用文件名
        filename_prefix = f'{commodity}_{granu}_{self.train_startdate}_{self.train_enddate}'

        data_path_mapping = {
            'ETTH2': 'ETTH2.csv',
            'ETTH2_OT': 'ETTH2.csv',
            'RBL9_VOL2': 'RBL9_VOL2.csv',   # 5M,CLOSE,dim=512,5千条数据
            'RBL9_VOL4': 'RBL9_VOL4.csv',   # 5M,CLOSE,dim=128,stride=5,共1万条数据
            'RBL9_cmcma':filename_prefix+'_cmcma.csv',
            'RBL9_fcrate_ma':filename_prefix+'_fcrate.csv',
            'RBL9_cm_cmgap': filename_prefix + '_cm_cmgap.csv',
            'RBL9_cm12':filename_prefix + '_cm.csv',
        }

        try:
            self.data_path = data_path_mapping[self.data]
        except KeyError:
            raise ValueError(f"data_path_mapping 中没有找到 '{self.data}' 的KEY值。")
        #self.data_path = 'ETTh2.csv'   #'RBL9_VOL2.csv'

        '''
        M（Multivariate）：这表示多变量预测多变量。在这种情况下，模型的任务是同时预测多个不同的变量或特征。这意味着输入数据和输出数据都包含多个变量。        
        S（Univariate）：这表示单变量预测单变量。在这种情况下，模型的任务是针对单个变量或特征进行预测。这意味着输入数据和输出数据都仅包含一个变量。        
        MS（Multivariate predict Univariate）：这表示多变量预测单变量。在这种情况下，模型的任务是使用多个变量的信息来预测单个变量的值。通常，输入数据包含多个变量，但输出数据只包含一个变量的预测结果。
        '''
        self.features = 'M'    #默认 M。大部分情况下，使用M或者MS。 较少使用S
        self.target = 'close'   #预测目标如果是S或者MS，单变量预测单变量，或者多变量预测单变量

        self.freq = 't' #'h'
        self.detail_freq = self.freq



        # 输入数据的维度，列数. 这个要根据数据文件中需要使用的列数来定
        # 需要包括date
        needcols_mapping = {
            'ETTH2': ['date', 'HUFL', 'HULL', 'MUFL', 'MULL', 'LUFL', 'LULL', 'OT'],
            'ETTH2_OT': ['date','OT'],
            'RBL9_VOL2': ['date', 'open', 'high', 'low', 'close', 'vol'],
            'RBL9_VOL4': ['date', 'close'],
            'RBL9_cmmse_v1': ['date','open', 'high', 'low', 'close','vol',
                              'cm12','cm25','cm36','cm50','cm75','cm100','cm150',
                              'mse12','mse25','mse36','mse50','mse75','mse100',
                              'cma12','cma25','cma36','cma50','cma75','cma100',
                              ],
            'RBL9_cm12':['date', 'cm12'],
        }
        #self.needcols = needcols_mapping[self.data]#self.data.upper()

        #.get(key, '') 是字典的方法，如果字典中存在键 key，则返回对应的值；如果不存在，就返回默认值 ''（空字符串）。
        #这样不需要每个数据文件都设置neecols
        self.needcols = needcols_mapping.get(self.data, '')


        #10/17 这段代码还不能放到exp_informer 调用needcols的地方。因为后面enc_in的计算还要用到
        #如果字典中不存在，则使用全部列，从源文件中获得全部的列名。
        if self.needcols == '':
            #另一种获得列名的方法
            # df = pd.read_csv(self.data_path)
            # self.needcols = df.columns.tolist()

            with open(self.root_path+self.data_path, 'r', newline='') as file:
                # 使用 csv.reader 读取文件
                reader = csv.reader(file)

                # 读取第一行（列名）
                self.needcols = next(reader)



        #数据集的参数
        #10/10 好像没有用到 self.n_encoder_inputs = 20
        #self.n_decoder_inputs = 20

        #-------- 训练参数 ---------------
        self.model = 'informer'

        # 输入序列长度
        self.seq_len = 80 #160 #10/8 默认 96

        # 输出时，需要部分已有数据的长度，和预测数据的长度
        self.label_len = 60 #140 #默认 48
        self.pred_len = 20 #默认24

        '''
           'ETTh2':{'data':'ETTh2.csv','T':'OT','M':[7,7,7],'S':[1,1,1],'MS':[7,7,1]},
            
            args.target = data_info['T']
            args.enc_in, args.dec_in, args.c_out = data_info[args.features]
        '''
        #enc_in,dec_in,c_out，要根据feature的类型，进行变动。
        tmplen = len(self.needcols)-1  # 这里是源数据的有效的维度（列数）， 扣除date列
        self.enc_in = tmplen #7
        self.dec_in = tmplen
        self.c_out = tmplen

        self.d_model = 256      #默认512 ？？是否和用于训练的指标数量有关？。如果指标少，可以小一点，如果多，可以大一点。
        self.batch_size = 32 #32 #每个批次里的sequence数量
        self.n_heads = 8
        self.e_layers = 2
        self.d_layers = 1
        self.s_layers = '3,2,1'
        self.d_ff = 2048
        self.factor = 5
        self.padding = 0
        self.distil = True
        self.dropout = 0.05
        self.attn = 'prob'
        self.embed = 'timeF'
        self.activation = 'gelu'
        self.output_attention = True  # 默认是True
        self.mix = True
        self.cols = None
        self.num_workers = 0

        # 每两个SEQ之间，要有步长间隔（移动窗口），避免相邻的数据反复训练。一般3-20，默认5。根据粒度不同来设置。
        # 等于是整个数据集的长度缩减了N倍。如果数据集本来就很短，STEP设成1就可以了。
        self.train_stride = 1

        #todo:设成TRUE时有错误，要修改
        self.result_has_times = False #9/30增加 最终返回的数值，是否包含。影响预测的画图。不影响模型
        self.inverse = False #9/28 默认False 模型产生的数据，是否转成原始数据
        self.true_prelength = min(self.seq_len,160) #10/20 最大不能超过seq_len #10/8 40 #10/1 test产生的True数据，前面额外增加的数据长度。默认是0



        #------ 以上都是影响模型的主要参数，会影响setting-------
        # setting record of experiments
        # 主要的参数构造一个字符串，用于保存模型的文件名，方便区别不同的训练、测试的参数。
        self.setting = '{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_at{}_fc{}_eb{}_dt{}_mx{}_stride{}'.format(
            self.model, self.data, granu,self.features,
            self.seq_len, self.label_len, self.pred_len,
            self.d_model, self.n_heads, self.e_layers, self.d_layers, self.d_ff, self.attn, self.factor,
            self.embed, self.distil, self.mix,self.train_stride)


        #训练损失数据画图
        self.drawpic_everyepoch_trainloss = True #每个train epoch内部产生的loss数据
        self.drawpic_allepoch_loss = True

        #保存训练数据到数据文件
        self.savefile_allepoch_loss = False #已经保存在断点里，这个可以训练结束后，补充保存，不需要每次训练结束都保存
        self.test_save_csv = True #preds,trues，是否要保存为csv文件。必须保存为npy。


        #train的损失数据，保存目录
        self.save_lossdir = "results/" + self.setting + "/pic/train/loss/"+self.date_time_str+"/"

        #test的统计数据，保存目录
        self.savedir_testdata = "results/" + self.setting + "/test/"+self.date_time_str+"/"
        self.savedir_testpic = "results/" + self.setting + "/pic/test/"+self.date_time_str+"/"

        # pred的统计数据
        self.savedir_preddata = "results/" + self.setting + "/pred/"+self.date_time_str+"/"
        self.savedir_predpic = "results/" + self.setting + "/pic/pred/"+self.date_time_str+"/"

        #epoch级的断点
        self.checkpoint_basedir = './checkpoints/'
        self.checkpoint_dir = os.path.join(self.checkpoint_basedir, self.setting)+"/"
        self.train_checkpoint_path = self.checkpoint_dir+"train_checkpoint.pth"
        self.bestmodel_path = self.checkpoint_dir+ "bestmodel.pth"

        #step级的（trian_loader内部循环）的断点
        self.step_checkpoint_path = self.checkpoint_dir+"train_step_checkpoint.pth"


        # ---------- 流程总开关 -----------------
        # self.do_train = True
        # self.do_test = False
        self.do_train = False
        self.do_test = True

        self.do_predict = False #默认 False

        self.train_ratio, self.val_ratio, self.test_ratio = 0.6, 0.38, 0.02  # 设置训练、验证和测试集的比例

        #---------- train  参数 -----------------
        #测试次数的参数
        self.itr = 1 # 2
        self.train_epochs = 20 #6


        #起始日期不一定和数据文件中的精确对应，设定一个月份范围即可
        # 10/15 self.train_startdate ='2023-09-01'
        # self.train_enddate = '2023-10-31'

        # 训练过程中，重新训练 or 继续训练
        self.load_checkpoint = True #Fasle则表示重新开始训练
        self.checkpoint_save_freq = 1  # 每N次epoch,保存一次断点。默认为1，也可以设为2、3，但不要太大。
        self.save_checkpoint = True  # 开启EPOCH级的断点保存。默认为TRUE，这个一般不要修改。



        # 开启STEP级的断点保存。默认为TRUE.正式部署的时候可以设为FALSE，提高效率。
        #load_checkpoint 和 load_step_checkpoint 都为TRUE时，优先使用 STEP
        self.load_step_checkpoint = True #True:LOAD step断点数据。 False:不LOAD
        self.step_checkpoint_freq = 10 #每5-20次保存一次
        self.save_step_checkpoint = True #，这个一般不要修改。

        self.earlystop_patience = 8  # 超过4次epoch没有更好的分值出现，停止训练

        self.vali_begin_epoch = 0   # epoch超过N次后，启动验证计算。前面不需要每次都执行，浪费资源。默认为5
        self.validate_every = 1     #表示每N次epoch，才进行一次验证计算。可以设为1-5，减少验证所花费的时间。默认为2
        self.vali_data_ratio = 0.5 #只使用部分验证数据。可以设为 0.1-1
        self.vali_delta = 0.001     #早停训练判断额浮动值，是一个百分数
        self.max_debug_count = 100000 #默认设成很大的数值，不影响训练。调试的时候，设成一个很小的数值，1-5，以便减少次数，提高速度。

        #---------- TEST 参数 -----------------
        self.run_testcal = True #test流程中，是否进行test的计算。默认True.如果只是要画图，则设为False
        self.test_dataloder_runtimes = 0.3 #0.1 ，for test_loader 的循环次数或比例。不需要对TEST数据集进行全部计算。
        self.test_pic_number = 20    #30 10/5 test 画pred/true走势对比图片的数量，
        self.draw_multi_cols = 0 #10/18 单独预测收盘价，还是预测多个指标

        #额外的测试数据文件路径
        #列名默认和主数据文件一致
        self.use_spec_testdata = False #使用额外的测试数据文件。默认 False
        self.testdata_filepath = 'RBL9_testdata_1.csv'
        self.test_startdate ='2021-01-01'
        self.test_enddate = '2021-01-31'

        #---------- PRED 参数 -----------------

        #10/2 attn画热力图的参数
        # 0：不画图
        # 1：计算batch和head的总体平均值，
        # 2：在head维度上，计算平均值
        # 3：不计算平均值，对每个batch和每个head都画热力图
        self.attn_pic_type = 1
        self.showpic = 0 # 正式运行的时候，只保存图片，不在pycharm内显示,show=False.

        self.learning_rate = 0.0001
        #10/3 暂时屏蔽，没有用 self.des = 'test' #Experiment description (defaults to test)
        self.loss = 'mse'


        self.lradj = 'type1'
        self.use_amp = False
        self.use_gpu = True
        self.gpu = 0
        self.use_multi_gpu = False
        self.devices = '0,1,2,3'

        self.use_gpu = True if torch.cuda.is_available() and self.use_gpu else False

        if self.use_gpu and self.use_multi_gpu:
            self.devices = self.devices.replace(' ', '')
            device_ids = self.devices.split(',')
            self.device_ids = [int(id_) for id_ in device_ids]
            self.gpu = self.device_ids[0]






    def print_config(self):
        print("Configuration...:")
        for attr, value in vars(self).items():
            print(f"{attr}: {value}")

    def get_namespace(self):
        # 创建一个命名空间对象
        namespace = Namespace()

        # 将所有属性装入命名空间对象
        for attr, value in vars(self).items():
            setattr(namespace, attr, value)

        return namespace

# # 创建一个配置对象
config = Config()
#
# config.print_config()

# 调用 get_namespace 函数将属性装入命名空间对象
namespace = config.get_namespace()

# 访问命名空间中的属性
# print(namespace.data)  # 输出 'ETTh1'
# print(namespace.seq_len)  # 输出 96

# 使用 vars() 函数将命名空间对象转换为字典
namespace_dict = vars(namespace)

# 调试用。遍历字典并打印键和值
# for key, value in namespace_dict.items():
#     print(f"{key}: {value}")