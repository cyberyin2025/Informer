# Research version derived from Informer2020 (https://github.com/zhouhaoyi/Informer2020).
# This file is part of the modified 2023 research implementation; see LICENSE.
# import argparse
# import os
import torch
import config
from exp.exp_informer import Exp_Informer
import numpy as np
import matplotlib.pyplot as plt
import datetime
import os
import pandas as pd
#from matplotlib.dates import DateFormatter, HourLocator
import utils.drawtools as drawtools
import glob

myconfig = config.Config()

args = myconfig.get_namespace()

namespace_dict = vars(args)

# 调试用：遍历字典并打印键和值
#for key, value in namespace_dict.items():
#    print(f"{key}: {value}")

Exp = Exp_Informer


#遍历几次，，训练一次，测试一次，再训练一次，再测试一次
#9/26 不需要执行多次，屏蔽这个itr参数
# for ii in range(args.itr):



def read_preds_trues():


    # 定义数据文件存储的根目录
    # 将路径分割为目录和文件名
    #config中self.savedir_testpic = "results/" + self.setting + "/pic/test/"+self.date_time_str+"/"，
    #要把最后一级目录去掉，返回test这一级的目录
    directory, _ = os.path.split(args.savedir_testdata)

    # 再次分割目录，获取目录到test
    root_directory, _ = os.path.split(directory)

    # 获取所有符合"%m%d_%H%M"格式的目录
    directories = glob.glob(os.path.join(root_directory, "[0-9][0-9][0-9][0-9]_[0-9][0-9][0-9][0-9]"))

    # 找到最新的目录
    latest_directory = max(directories, key=os.path.basename)

    # 读取数据文件（可以处理npy和csv文件）
    data_files = glob.glob(os.path.join(latest_directory, "*.[nN][pP][yY]")) + glob.glob(
        os.path.join(latest_directory, "*.[cC][sS][vV]"))

    test_preds = None
    test_trues = None

    for data_file in data_files:
        #只读取npy类型的文件
        if data_file.lower().endswith(".npy"):
            data = np.load(data_file)

            # 假设数据分为preds和trues
            if "preds" in data_file.lower():
                test_preds = data
            elif "trues" in data_file.lower():
                test_trues = data

        '''
        elif data_file.lower().endswith(".csv"):
            data = pd.read_csv(data_file)  # 读取为DF

            #不处理metrics.csv
            if "preds" in data_file.lower() or "trues" in data_file.lower():
                #读出的数据格式，[3697.554688],[3661.899414],[3681.629395],[3675.361084]，
                # 遍历每一行数据并处理，去除[]，转成浮点数
                # for i in range(len(data)):
                #     # 用逗号分割每一行数据，去掉方括号，然后将字符串转换为浮点数
                #     cleaned_data = [float(val.strip("[]")) for val in data[i][0].split(",")]
                #     # 用处理后的数据替换原始数据
                #     data[i] = cleaned_data



                # 使用applymap函数将每个单元格应用到数据中
                data = data.applymap(clean_cell)


                # 假设数据分为preds和trues,转成数组
                if "preds" in data_file.lower():
                    test_preds = data.values
                elif "trues" in data_file.lower():
                    test_trues = data.values
        '''

    # 检查数据是否成功加载
    if test_preds is not None and test_trues is not None:
        print("test preds,trues,数据成功加载")

        return test_preds, test_trues
    else:
        print("test preds,trues,未能成功加载数据")
        return None, None


ii = 0
'''
# setting record of experiments
# 主要的参数构造一个字符串，用于保存模型的文件名，方便区别不同的训练、测试的参数。
setting = '{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_at{}_fc{}_eb{}_dt{}_mx{}_{}_{}'.format(
    args.model, args.data, args.features,
            args.seq_len, args.label_len, args.pred_len,
            args.d_model, args.n_heads, args.e_layers, args.d_layers, args.d_ff, args.attn, args.factor,
            args.embed, args.distil, args.mix, args.des, ii)
'''
print('当前GPU是否可以用于计算：',torch.cuda.is_available())
#我：exp是一个Exp_Informer类，exp.model 是一个 Informer类
exp = Exp(args)

if args.do_train:
    print('>>>>>>>开始训练 : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(args.setting))

    exp.train(args.setting)

if args.do_test:
    print('>>>>>>>开始测试 : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(args.setting))
    # 9/28 exp.test(setting)

    #运行test()计算
    if args.run_testcal:
        exp.test(args.setting, True)

    #不管运行test与否，都从数据文件中读取preds,trues数据
    test_preds, test_trues = read_preds_trues()

    # 如果非空，把前面的原始数据，和预测数据，一起画出来
    if test_preds is not None:
        if args.draw_multi_cols==1:
            drawtools.drawPredTruepic_M_cols(test_preds, test_trues, args.result_has_times)
        else:
            drawtools.drawPredTruepic(test_preds,test_trues,args.result_has_times)

if args.do_predict:
    print('>>>>>>>开始预测 : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(args.setting))
    exp.predict(args.setting, True)

    #读出预测数据并画图
    prediction = np.load('./results/'+args.setting+'/real_prediction.npy')

    print(prediction.shape)

    # prediction = exp.predict( setting, True)

    plt.figure()
    #打印最后一列，
    pred_OT = prediction[0,:,-1]
    plt.plot(pred_OT)
    plt.show()

torch.cuda.empty_cache()

