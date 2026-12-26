# Research version derived from Informer2020 (https://github.com/zhouhaoyi/Informer2020).
# This file is part of the modified 2023 research implementation; see LICENSE.
import datetime
import torch
import numpy as np
import os
import matplotlib.pyplot as plt
import config
import random


myconfig = config.Config()
args = myconfig.get_namespace()


'''
attn,注意力权重形状 (32, 8, 96, 96) ，
32 表示批次大小（batch size），即一次处理的样本数量。
8 表示注意力头的数量（attention heads），即多头注意力的个数。
96 表示查询（query）序列长度（sequence length）。
96 表示键值对（key-value pairs）序列长度（sequence length）。

要用热力图来画出所有的注意力权重数据，需要画 32 * 8 = 256 张热力图。
每张热力图表示了一个样本在不同注意力头下的注意力权重分布。
具体地，对于第 i 个样本和第 j 个注意力头，可以通过取第 i 批次、第 j 头部的切片，获得一个 96 × 96 的矩阵，
该矩阵代表了这个样本在该头部的注意力权重分布。将该矩阵绘制为一张热力图。

因此，要画出所有的热力图，其中每张热力图表示了一个样本在一个注意力头下的注意力权重分布。共有 32 个样本和 8 个注意力头，
所以需要画 32 × 8 = 256 张热力图。每张热力图的大小为 96 × 96，表示了查询序列和键值对序列之间的注意力权重分布关系。

参数 attn_pic_type，
    0：不画图
    1：计算batch和head的总体平均值，
    2：在head维度上，计算平均值
    3：不计算平均值，对每个batch和每个head都画热力图
'''
def drawAttn(attn,attnindex,attn_pic_type,process_type):
    if attn_pic_type>0:
        #局部时间变量，区分不同的图片文件名。只使用时分秒
        hms_time_str = datetime.datetime.now().strftime("%H%M%S")

        # 保存热力图到文件
        save_dir = f"./results/{args.setting}/pic/train/attn/{args.date_time_str}/"
        #save_dir = "pic/train/encoder/attn/"+date_time_str+'/'

        if not os.path.exists(save_dir):
            os.makedirs(save_dir)

        batch_size, num_heads, seq_len, _ = attn.shape

        # 默认：对batch_size和num_heads，计算总的平均值，
        if attn_pic_type==1:
            #调试用 print('画图，注意力权重的总体平均值')

            # 计算总平均值
            total_mean = torch.mean(attn, axis=(0, 1)).detach().numpy()  # 或者dim=(0,1)

            plt.figure(figsize=(10, 10))
            plt.imshow(total_mean, cmap='hot', interpolation='nearest')
            plt.colorbar()
            plt.title('Attn 热力图')

            save_path = f'{save_dir}{hms_time_str}_{process_type}_attn_mean_total_{attnindex}.png'
            plt.savefig(save_path)

            if args.showpic:
                plt.show()
            plt.close()
        #对num_heads的维度，计算平均值，
        elif attn_pic_type==2:
            for i in range(batch_size):
                print('画图，第{}个batch的注意力权重平均值'.format(i))

                # 计算第i个样本的注意力权重平均值
                attn_mean = torch.mean(attn[i], axis=0).detach().numpy()

                plt.figure(figsize=(10, 10))
                plt.imshow(attn_mean, cmap='hot', interpolation='nearest')
                plt.colorbar()
                plt.title('Attn 热力图')

                save_path = f'{save_dir}{hms_time_str}_{process_type}_attn_mean_{attnindex}_{i}.png'
                plt.savefig(save_path)
                plt.close()


        # 画出所有热力图，每张热力图表示了一个batch在一个注意力头下的注意力权重分布
        elif attn_pic_type==3:

            for i in range(batch_size):
                for j in range(num_heads):
                    print('画图，第{}个batch、第{}个注意力头'.format(i, j))

                    # 提取第i个样本、第j个注意力头的注意力权重矩阵
                    attn_data = attn[i, j].detach().numpy()

                    plt.figure(figsize=(10, 10))
                    plt.imshow(attn_data, cmap='hot', interpolation='nearest')
                    plt.colorbar()
                    plt.title('Attn 热力图')

                    save_path = f'{save_dir}{hms_time_str}_{process_type}_attn_{attnindex}_{i}_{j}.png'
                    plt.savefig(save_path)
                    plt.close()



# 10/18 绘制预测值和真实值，多个输出指标
def drawPredTruepic_M_cols(preds,trues,data_hastime):
    allcols = args.needcols
    dspcols = ['cm12', 'cm26', 'cmgap12', 'cmgap26']


    def every_fourth(l):
        return l[::4]

    # 定义保存图片文件的目录路径
    picdir = args.savedir_testpic
    if not os.path.exists(picdir):
        os.makedirs(picdir)

    title = 'test结果，pred,true'

    # 收盘价处在第几列的index。不管有没有实际日期，这个列数是相同的。没有实际日期的也有序号列。
    closeindex_nodate = 1

    # 从preds，trues数组中，随机选择几行来画图
    num_rows = len(preds)  # 假设数组的行数相同
    row_indices = random.sample(range(num_rows), args.test_pic_number)

    print(f'画{args.test_pic_number}张pred-true走势对比图,{row_indices}')

    for rowcount in row_indices:
        filepath = picdir + f"_test_pred_true_{rowcount}.png"

        # 从随机行索引中读取数据
        pred_row = preds[rowcount]
        true_row = trues[rowcount]

        #12/18 plt.figure(figsize=(12, 8))
        # 计算图片高度
        num_cols = len(dspcols)
        height = 2 + (num_cols - 1) * 4  # 2 for the first column, plus 4 for each additional column

        # 设置图片的尺寸
        plt.figure(figsize=(12, height))


        for i, col in enumerate(dspcols):
            '''
            在 matplotlib 中，子图的行数和列数都是从1开始计数的，而不是从0开始。
            三个参数分别表示子图的行数、列数和当前子图的位置。     
            第一个参数 len(cols) + 1 是子图的总行数，它表示在主图中有多少行子图。
            第二个参数 1 是子图的总列数，通常用于定义子图的布局。在这里，我们将每个子图都放在一列中，所以总列数为1。
            第三个参数 i + 1 是当前子图的位置。在循循环中，i 从0开始递增，表示不同的列数据，而 i + 1 表示当前子图的位置，从1开始计数。

            '''
            plt.subplot(len(dspcols)+1, 1, i+1)

            dspcol_index = allcols.index(col)
            if data_hastime:
                # 从第一行提取日期和列值
                pred_dates = [datetime.datetime.strptime(row[0], "%Y-%m-%dT%H:%M:%S.%f000") for row in pred_row]
                pred_col_values = [row[dspcol_index] for row in pred_row]

                pred_dates = [date.strftime("%m-%d %H:%M") for date in pred_dates]
                pred_col_values = [float(value) for value in pred_col_values]

                true_row = trues[rowcount]
                true_dates = [datetime.datetime.strptime(row[0], "%Y-%m-%dT%H:%M:%S.%f000") for row in true_row]
                true_col_values = [row[dspcol_index] for row in true_row]

                true_dates = [date.strftime("%m-%d %H:%M") for date in true_dates]
                true_col_values = [float(value) for value in true_col_values]

                plt.plot(true_dates, true_col_values, color='blue', label=f'实际 {col}: 蓝线')
                plt.plot(pred_dates, pred_col_values, color='red', linestyle='--', label=f'预测 {col}: 红线')
                plt.title(f'{col} 对比')
                plt.xlabel('times')
                plt.ylabel(col)
                plt.legend()
                plt.grid(True)

                plt.xticks(every_fourth(true_dates), rotation=45)  # 每四个刻度显示一次

            else:
                # 没有日期列，增加一个序号列，使得两个数组对齐
                pred_shape = pred_row.shape
                true_shape = true_row.shape

                # 创建带有序号的数组，true_indices 从 0 到 true_shape[0]-1，
                # pred_indices 从 true_shape[0]-pred_shape[0] 到 true_shape[0]-1
                true_indices = np.arange(true_shape[0])
                pred_indices = np.arange(true_shape[0] - pred_shape[0], true_shape[0])

                # 将序号转换为整数
                true_indices = true_indices.astype(int)
                pred_indices = pred_indices.astype(int)

                # 在每个数组的最前面插入序号列
                pred_row_with_indices = np.column_stack((pred_indices, pred_row))
                true_row_with_indices = np.column_stack((true_indices, true_row))


                pred_col_values = [float(row[dspcol_index]) for row in pred_row_with_indices]
                true_col_values = [float(row[dspcol_index]) for row in true_row_with_indices]

                plt.plot(true_indices, true_col_values, color='blue', label=f'实际 {col}: 蓝线')
                plt.plot(pred_indices, pred_col_values, color='red', linestyle='--', label=f'预测 {col}: 红线')
                plt.title(f'{col} 对比')
                plt.xlabel('times')
                plt.ylabel(col)
                plt.legend()
                plt.grid(True)
                plt.xticks(every_fourth(true_indices), rotation=45)  # 每四个刻度显示一次

        # 绘制收盘价
        plt.subplot(len(dspcols) + 1, 1, len(dspcols) + 1)
        if data_hastime:
            pred_dates = [datetime.datetime.strptime(row[0], "%Y-%m-%dT%H:%M:%S.%f000") for row in pred_row]
            pred_close = [row[closeindex_nodate] for row in pred_row]

            pred_dates = [date.strftime("%m-%d %H:%M") for date in pred_dates]
            pred_close = [float(value) for value in pred_close]

            true_row = trues[rowcount]
            true_dates = [datetime.datetime.strptime(row[0], "%Y-%m-%dT%H:%M:%S.%f000") for row in true_row]
            true_close = [row[closeindex_nodate] for row in true_row]

            true_dates = [date.strftime("%m-%d %H:%M") for date in true_dates]
            true_close = [float(value) for value in true_close]

            plt.plot(true_dates, true_close, color='blue', label='实际：蓝线')
            plt.plot(pred_dates, pred_close, color='red', linestyle='--', label='预测：红线')

            # 添加两条预测曲线
            pred_close_cm12_gap12 = [row[allcols.index('cm12')] + row[allcols.index('cmgap12')] for row in pred_row]
            pred_close_cm26_gap26 = [row[allcols.index('cm26')] + row[allcols.index('cmgap26')] for row in pred_row]
            plt.plot(pred_dates, pred_close_cm12_gap12, color='green', linestyle='--', label='预测 cm12+cmgap12：绿线')
            plt.plot(pred_dates, pred_close_cm26_gap26, color='purple', linestyle='--', label='预测 cm26+cmgap26：紫线')


            plt.title('收盘价对比')
            plt.xlabel('times')
            plt.ylabel('close')
            plt.legend()
            plt.grid(True)
            plt.xticks(every_fourth(true_dates), rotation=45)  # 每四个刻度显示一次

        else:
            #没有日期列，增加一个序号列，使得两个数组对齐
            pred_shape = pred_row.shape
            true_shape = true_row.shape

            # 创建带有序号的数组，true_indices 从 0 到 true_shape[0]-1，
            # pred_indices 从 true_shape[0]-pred_shape[0] 到 true_shape[0]-1
            true_indices = np.arange(true_shape[0])
            pred_indices = np.arange(true_shape[0] - pred_shape[0], true_shape[0])

            # 将序号转换为整数
            true_indices = true_indices.astype(int)
            pred_indices = pred_indices.astype(int)

            # 在每个数组的最前面插入序号列
            pred_row_with_indices = np.column_stack((pred_indices, pred_row))
            true_row_with_indices = np.column_stack((true_indices, true_row))

            pred_close = [float(row[closeindex_nodate]) for row in pred_row_with_indices]
            true_close = [float(row[closeindex_nodate]) for row in true_row_with_indices]

            plt.plot(true_indices, true_close, color='blue', label='实际：蓝线')
            plt.plot(pred_indices, pred_close, color='red', linestyle='--', label='预测：红线')

            # 添加两条预测曲线
            pred_close_cm12_gap12 = [row[allcols.index('cm12')] + row[allcols.index('cmgap12')] for row in pred_row]
            pred_close_cm26_gap26 = [row[allcols.index('cm26')] + row[allcols.index('cmgap26')] for row in pred_row]
            plt.plot(pred_indices, pred_close_cm12_gap12, color='green', linestyle='--', label='预测 cm12+cmgap12：绿线')
            plt.plot(pred_indices, pred_close_cm26_gap26, color='purple', linestyle='--', label='预测 cm26+cmgap26：紫线')


            plt.title('收盘价对比')
            plt.xlabel('times')
            plt.ylabel('close')
            plt.legend()
            plt.grid(True)
            plt.xticks(every_fourth(true_indices), rotation=45)  # 每四个刻度显示一次

        plt.tight_layout()

        # 这段代码还设置了axes.unicode_minus参数，防止在保存图像时负号'-'显示为方块。
        plt.rcParams['font.sans-serif'] = ['SimHei']  # 指定默认字体为SimHei
        plt.rcParams['axes.unicode_minus'] = False  # 解决保存图像是负号'-'显示为方块的问题

        plt.savefig(filepath)

        # 先保存图片，再画图。否则可能不能保存图片
        # if args.showpic:
        plt.show()
        plt.close()




# 绘制预测值和真实值
def drawPredTruepic(preds,trues,data_hastime):
    def every_fourth(l):
        return l[::4]


    # 定义保存图片文件的目录路径
    picdir = args.savedir_testpic
    if not os.path.exists(picdir):
        os.makedirs(picdir)

    title = 'test结果，pred,true'


    #收盘价处在第几列的index。不管有没有实际日期，这个列数是相同的。没有实际日期的也有序号列。
    closeindex_nodate = 1 #1

    #rowcount = 0
    #画5张图从。0到4，循环5次
    # for rowcount in range(args.test_pic_number):
    #
    #     # 局部时间变量，区分不同的图片文件名。只使用时分秒
    #     #hms_time_str = datetime.datetime.now().strftime("%H%M%S")
    #     filepath = picdir+f"_test_pred_true_{rowcount}.png"
    #
    #     # 假设你有名为'preds'的数组，你想要绘制第一行（索引为0的行）
    #     pred_row = preds[rowcount]
    #     true_row = trues[rowcount]

    #从preds，trues数组中，随机选择几行来画图
    num_rows = len(preds)  # 假设数组的行数相同
    row_indices = random.sample(range(num_rows), args.test_pic_number)

    print(f'画{args.test_pic_number}张pred-true走势对比图,{row_indices}')

    for rowcount in row_indices:
        filepath = picdir+f"_test_pred_true_{rowcount}.png"

        # 从随机行索引中读取数据
        pred_row = preds[rowcount]
        true_row = trues[rowcount]
        # 在这里执行你的操作，针对每次不同的
        if data_hastime:
            # 从第一行提取日期和CLOSE值
            #dates里的类型是datetime.datetime
            pred_dates = [datetime.datetime.strptime(row[0], "%Y-%m-%dT%H:%M:%S.%f000") for row in pred_row]
            pred_close = [row[closeindex_nodate] for row in pred_row]  # CLOSE值在第5列（索引为4）

            #把datetime类型，转成字符串
            pred_dates = [date.strftime("%m-%d %H:%M") for date in pred_dates] #%Y-
            pred_close = [float(value) for value in pred_close]

            #trues数据
            true_row = trues[rowcount]
            true_dates = [datetime.datetime.strptime(row[0], "%Y-%m-%dT%H:%M:%S.%f000") for row in true_row]
            true_close = [row[closeindex_nodate] for row in true_row]  # CLOSE值在第5列（索引为4）

            true_dates = [date.strftime("%m-%d %H:%M") for date in true_dates]
            true_close = [float(value) for value in true_close]

            #fig, ax = plt.subplots()
            #ax.xaxis.set_major_locator(HourLocator(interval=2))  # 这里设置为每隔1天显示一次日期

            plt.figure()
            #true_dates开始的时间比pred_dates早，plot语句要放在前面。
            plt.plot(true_dates, true_close,  color='blue', label='实际：蓝线') #marker='.',
            plt.plot(pred_dates, pred_close,  color='red', linestyle='--', label='预测：红线') #marker='.',
            plt.title(title)
            plt.xlabel('times')
            plt.ylabel('close')
            plt.legend()  # 添加图例
            plt.grid(True)

            # 设置横轴刻度，不包含dates里没有的时间点
            plt.xticks(every_fourth(true_dates), rotation=45)    #每四个刻度显示一次

            #显示全部日期刻度
            #date_ticks = true_dates
            #plt.xticks(date_ticks, rotation=45)  # 这里rotation可以旋转日期标签，以便更好地显示

        else:
            #没有日期列，增加一个序号列，使得两个数组对齐
            pred_shape = pred_row.shape
            true_shape = true_row.shape

            # 创建带有序号的数组，true_indices 从 0 到 true_shape[0]-1，
            # pred_indices 从 true_shape[0]-pred_shape[0] 到 true_shape[0]-1
            true_indices = np.arange(true_shape[0])
            pred_indices = np.arange(true_shape[0] - pred_shape[0], true_shape[0])

            # 将序号转换为整数
            true_indices = true_indices.astype(int)
            pred_indices = pred_indices.astype(int)

            # 在每个数组的最前面插入序号列
            pred_row_with_indices = np.column_stack((pred_indices, pred_row))
            true_row_with_indices = np.column_stack((true_indices, true_row))

            pred_close = [float(row[closeindex_nodate]) for row in pred_row_with_indices]  #没有日期列，CLOSE值在第4列（索引为3）
            true_close = [float(row[closeindex_nodate]) for row in true_row_with_indices]

            # fig, ax = plt.subplots()
            # ax.xaxis.set_major_locator(HourLocator(interval=2))  # 这里设置为每隔1天显示一次日期

            plt.figure()
            # true_dates开始的时间比pred_dates早，plot语句要放在前面。
            plt.plot(true_indices,true_close, color='blue', label='实际：蓝线')  # marker='.',
            plt.plot(pred_indices,pred_close, color='red', linestyle='--', label='预测：红线')  # marker='.',
            plt.title(title)
            plt.xlabel('times')
            plt.ylabel('close')
            plt.legend()  # 添加图例
            plt.grid(True)
            plt.xticks(every_fourth(true_indices), rotation=45)    #每四个刻度显示一次

        #~if else

        plt.tight_layout()

        #这段代码还设置了axes.unicode_minus参数，防止在保存图像时负号'-'显示为方块。
        plt.rcParams['font.sans-serif'] = ['SimHei']  # 指定默认字体为SimHei
        plt.rcParams['axes.unicode_minus'] = False  # 解决保存图像是负号'-'显示为方块的问题

        plt.savefig(filepath)

        #先保存图片，再画图。否则可能不能保存图片
        #if args.showpic:
        plt.show()
        plt.close()

    #~for

def drawPredTruepic2(preds,trues,filepath,title):
    plt.figure()

    # 打印 close列，
    pred_close = preds[2,:,3]
    true_close = trues[2,:,3]

    plt.plot(pred_close, 'r--', label='预测：红线')
    plt.plot(true_close, 'b-', label='实际：蓝线')

    plt.xlabel('时间')
    plt.ylabel('CLOSE')
    plt.legend()  # 添加图例
    plt.title(title)

    #这段代码还设置了axes.unicode_minus参数，防止在保存图像时负号'-'显示为方块。
    plt.rcParams['font.sans-serif'] = ['SimHei']  # 指定默认字体为SimHei
    plt.rcParams['axes.unicode_minus'] = False  # 解决保存图像是负号'-'显示为方块的问题

    plt.savefig(filepath)

    #先保存图片，再画图。否则可能不能保存图片
    plt.show()

    plt.close()