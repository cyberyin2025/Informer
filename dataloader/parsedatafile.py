# Research version derived from Informer2020 (https://github.com/zhouhaoyi/Informer2020).
# This file is part of the modified 2023 research implementation; see LICENSE.
import os
import pandas as pd
import numpy as np
import re
import config
import copy

import warnings
warnings.filterwarnings('ignore')

myconfig = config.Config()
args = myconfig.get_namespace()


#------------基础数据 --------------
granu = '5m'

m0 = 1
m1 = 3
m2 = 5
m3 = 10
m4 = 20
m5 = 40
m6 = 80
m7 = 160
m8 = 320
m9 = 640
m10 = 1280

m_list = [m1, m2, m3, m4, m5, m6, m7, m8, m9]
j_list = [1, 2, 3, 4, 5, 6, 7, 8, 9]

#------------计算T1-T6 --------------
def calculate_t4(periodflag):
    periodflag = periodflag.upper()

    #返回当前周期的主尺度jn
    if periodflag=='1D':
        t4 = 4
    elif periodflag == '1M':
        t4 = 7
    elif periodflag == '5M' or periodflag == '15M':
        t4 = 6
    elif periodflag == '30M' or periodflag == '60M':
        t4 = 5
    else:
        t4 = 5

    t3 = t4 - 1
    t2 = t4 - 2
    t1 = max(1, t4 - 3)
    t0 = max(0, t4 - 4)
    t5 = min(10, t4 + 1)
    t6 = min(10, t4 + 2)

    return t1, t2, t3, t4, t5, t6

periodflag = '5m'
t1, t2, t3, t4, t5, t6 = calculate_t4(periodflag)
print(f't4={t4},t1-t6:',t1, t2, t3, t4, t5, t6)


#根据不同的粒度，设置不同的参数值
#一些计算小周期的均值时的周期数
if periodflag == '1d':
    maperiod = 3
elif periodflag == '1m':
    maperiod = 8
elif periodflag == '5m':
    maperiod = 5
elif periodflag == '15m':
    maperiod = 5
elif periodflag == '30m':
    maperiod = 4
elif periodflag == '60m':
    maperiod = 4
else:
    maperiod = 5


hsl_percent = [12, 26, 36, 50, 76, 100, 150]
hsl_percent1 = [12, 26, 36, 50]

#---------- 计算t1m-t6m对应的周期 --------------
def calculate_txm(Tx):
    mapping = {
        1: m1, 2: m2, 3: m3, 4: m4, 5: m5, 6: m6, 7: m7, 8: m8, 9: m9, 10: m10
    }

    if Tx <= 1:
        return mapping[1]
    elif Tx <= 10:
        return mapping[Tx]
    else:
        return 0  # 或者你可以返回NODRAW


t1m = calculate_txm(t1)
t2m = calculate_txm(t2)
t3m = calculate_txm(t3)
t4m = calculate_txm(t4)
t5m = calculate_txm(t5)
t6m = calculate_txm(t6)

print('t1m-t6m:',t1m, t2m, t3m, t4m, t5m, t6m)


#获得商品的最小交易单位
def getMindiff(commodity_type):
    '''所有期货类型
    'IC','IF','IH','IM','TF','T','TL','TS','AP','CF','CJ','CY','FG','MA','OI','PF','PK','PX','RM','RS','SA','SF','SH','SM','SR','TA','UR','WH','A','B','C','CS','EB','EG','FB','I','JD','J','JM','LH','L','M','PG','P','PP','RR','V','Y','AG','AL','AO','AU','BC','BR','BU','CU','EC','FU','HC','LU','NI','NR','PB','RB','RU','SC','SN','SP','SS','WR','ZN'
    '''

    # 根据商品类型分配 mindiff 值
    if commodity_type in ['PF']:
        mindiff = 2
    elif commodity_type in [ 'SC',]:
        mindiff = 3
    else:
        mindiff = 1  # 默认 mindiff 值

    # 打印商品类型的 mindiff 值
    print(f'{commodity_type}的最小交易单位mindiff: {mindiff}')

    return mindiff


'''作废
#调整列名，把相同列名前缀的列，排在一起
有的前缀，字符有重复，例如cmcma和cmcma_curv，会产生错误。
此时，把重名的列名改名，然后再进行排序，
最后再把列名改回来。

def adjust_column(df):

    #返回df之前，把列表[cmgap,mse,gappow]里的字符串开头的列名，同样前缀的列名，数字从小到大，放在一起。
    def sort_columns_by_prefix(df, prefix):
        # 获取所有以指定前缀开头的列名
        columns_with_prefix = [col for col in df.columns if col.startswith(prefix)]

        # 按列名的数字部分排序
        sorted_columns = sorted(columns_with_prefix, key=lambda col: int(col[len(prefix):]))

        return sorted_columns


    prefixes = ['cmgap', 'gappow', 'mse', 'cmcma']


    # 需要增加前缀的列名
    prefixes_to_change = ['cmcma_curv','cmmse_grow','cmmse_curv']
    tmp_prefix = 'xx_'

    for prefix in prefixes_to_change:
        for suffix in hsl_percent:
            old_column_name = f'{prefix}{suffix}'
            new_column_name = f'{tmp_prefix}{old_column_name}'
            if old_column_name in df.columns:
                df.rename(columns={old_column_name: new_column_name}, inplace=True)


        # 将prefixes_to_change中的每个字符串前加上"xx_"
        new_prefixes_to_change = [f'xx_{prefix}' for prefix in prefixes_to_change]

        # 将新的前缀列表与原来的前缀列表拼接
        prefixes = prefixes + new_prefixes_to_change


    # 按前缀排序
    new_columns = []

    for prefix in prefixes:
        sorted_columns = sort_columns_by_prefix(df, prefix)
        new_columns.extend(sorted_columns)

    # 将新的列名与其他列名合并，以获取最终的列顺序
    final_columns = [col for col in df.columns if col not in new_columns]
    final_columns.extend(new_columns)

    # 创建一个新DataFrame，列名按指定前缀重新排序，同时保留其他列
    df = df[final_columns]

    # 把df里所有带有xx_前缀的列名里的xx_删除，恢复正常
    all_columns = df.columns

    # 过滤出带有'xx_'前缀的列名
    xx_prefixed_columns = [col for col in all_columns if col.startswith(tmp_prefix)]

    # 去除前缀
    new_column_names = [col.replace(tmp_prefix, '') for col in xx_prefixed_columns]

    # 创建一个映射字典，将旧列名映射到新列名
    column_mapping = {xx_prefixed_columns[i]: new_column_names[i] for i in range(len(xx_prefixed_columns))}

    # 重命名列
    df = df.rename(columns=column_mapping)
    return df
'''

#在这个函数里，把collist里的列名，按collist的顺序，在df里重新排列。
#其他列的顺序不改变。#排序的列，放在其他列的后面。
def adjust_column2(df,collist):
    # 获取 DataFrame 中的列名
    column_names = df.columns

    # 创建一个新的列名列表，包含 collist 中的列名
    new_column_order = [col for col in column_names if col not in collist]

    # 将 collist 中的列名追加到新列名列表后面
    new_column_order += collist

    # 创建新 DataFrame，列名按新的顺序排列
    df = df[new_column_order]

    return df

#从源数据文件，读取基础数据,close,vol等，选择时间区间
def read_train_datafile(df,needcols,startdate,enddate):
    print('从源数据文件中读取基础数据,close,vol等，选择时间区间。')
    #df_raw = pd.read_csv(src_filepath, header=0)
    #列名改成小写
    #df_raw.columns = df_raw.columns.str.lower()

    # 筛选需要的列
    #needcols = [col.lower() for col in args.needcols]
    data = df[needcols]

    # 转换日期列的格式
    data['date'] = pd.to_datetime(data['date'], format='%Y/%m/%d-%H:%M')

    # 设置时间范围
    data = data[(data['date'] >= startdate) & (data['date'] <= enddate)]

    # # 根据开始和结束日期生成需要替换的目标日期字符串
    # date_range_str = f"{startdate}_{enddate}"
    #
    # # 检查dst_filepath中是否包含日期范围字符串，并进行替换
    # if re.search(r"\d{6}_\d{6}", dst_filepath):
    #     dst_filepath = re.sub(r"\d{6}_\d{6}", date_range_str, dst_filepath)

    # 将结果写入新的CSV文件
    #data.to_csv(dst_filepath, index=False)

    return data


#根据基础数据计算指标，bv,myhsl,hslbar,保存到新的文件中
def cal_hslbar(src_filepath,dst_filepath):
    print('计算指标 bv,myhsl,hslbar。')

    #df = pd.read_csv(src_filepath, header=0)

    #计算K线中枢价格bv
    #BV:=(H+L+2*C)/4;
    def cal_bv(row):
        high = row['high']
        low = row['low']
        close = row['close']
        # 在这里添加计算 bv 的逻辑，替代下面的示例
        bv = (high + low +close*2)/4
        return bv

    # 调用 cal_bv 函数并将结果存储到新的列 'bv'
    df['bv'] = df.apply(cal_bv, axis=1)

    # ---------计算换手率 myhsl--------
    # 计算MYCAPITAL。最近T6M根K线的累计成交量
    df['mycapital'] = df['vol'].rolling(window=t6m).sum()

    # 计算MYHSL列
    df['myhsl'] = 100 * df['vol'] / df['mycapital']

    # 计算HSLBAR

    # 遍历阈值列表，计算对应的HSLBAR列
    df['myhsl'] = df['myhsl'].fillna(0)

    # 遍历每个阈值，计算对应的hslbar
    #通达信：HSLBAR12 :=MAX(1,SUMBARS(MYHSL,12*NCAP ));
    for threshold in hsl_percent:
        hslbar_column = f'hslbar{threshold}'
        df[hslbar_column] = 0  # 初始化列

        for index, row in df.iterrows():
            cumsum = 0
            n = 0

            # 从当前行开始向前计算累积值
            for i in range(index, -1, -1):
                cumsum += df.at[i, 'myhsl']
                n += 1

                if cumsum >= threshold:
                    df.at[index, hslbar_column] = max(n, 1)
                    break


    #print(df.tail(10))
    # df.columns = df.columns.str.lower()#列名都改成小写

    # 保存DataFrame到CSV文件，禁用科学计数法
    #df.to_csv(dst_filepath, float_format='%.5f', index=False)

    #print(df[['date','myhsl','hslbar12','hslbar26','hslbar36','hslbar50','hslbar76','hslbar100']].tail(10))
    #print(df[['date','myhsl']].tail(10))

    return df

#计算筹码线cm12-cm150,
def cal_cmline(df):

    print('计算指标 cm12-cm150')

    #df = pd.read_csv(src_filepath, header=0)

    #计算筹码线 CM12-CM150
    #通达信：CM12 :SUM(VOL*BV,HSLBAR12 )/SUM(VOL,HSLBAR12 );
    for percent in hsl_percent:

        # 设置CM12到CM150列。动态生成相关的列名
        col_name = f'cm{percent}'
        hslbar_col_name = f'hslbar{percent}'

        # 初始化CM列
        df[col_name] = 0  # 初始化'cmxx'列

        for index, row in df.iterrows():
            N = int(row[hslbar_col_name])

            # 计算'vol*bv'列的累积和，窗口大小根据'hslbar12'的值动态确定
            vol_bv_cumsum = (df['vol'] * df['bv']).iloc[max(index - N + 1, 0):index + 1].sum()

            # 计算'vol'列的累积和，同样使用动态的窗口大小
            vol_cumsum = df['vol'].iloc[max(index - N + 1, 0):index + 1].sum()

            # 计算'cmxx'列的值
            df.at[index, col_name] = vol_bv_cumsum / vol_cumsum



    #print(df.tail(10))
    # 保存DataFrame到CSV文件，禁用科学计数法
    #df.to_csv(dst_filepath, float_format='%.3f', index=False)

    return df

#计算cmgap等指标
def cal_cmgap(df):
    print('计算指标 cmgap,cmcma,cmcma_curv,gappow,mse,cmcma,cmcma_curv,cmmse_curv')
    #apply使用的函数

    def calculate_cmcma(row, suffix):
        # 通达信指标：RATE12 :=LARGE*SUM(CMAGAP12 ,HSLBAR12  )/(MA(BV,5)*HSLBAR12  );
        large = 1000

        cmgap_col = f'cmgap{suffix}'
        hslbar_col = f'hslbar{suffix}'

        N = int(row[hslbar_col])  # 使用每行的hslbar值作为窗口大小

        # Calculate SUM(CMAGAP12, HSLBAR12)
        cmgap_window = df[cmgap_col].iloc[max(0, row.name - N + 1):row.name + 1]
        sum_cmgap = cmgap_window.sum()

        # Calculate MA(BV, 5)
        bv_window = df['bv'].iloc[max(0, row.name - 5 + 1):row.name + 1]
        ma_bv = bv_window.mean()

        # Calculate RATE12
        cmcma_data = large * (sum_cmgap / (ma_bv * row[hslbar_col]))
        
        return cmcma_data
    
    
    def calculate_mse(row, suffix):
        gappow_col = f'gappow{suffix}'
        hslbar_col = f'hslbar{suffix}'

        window_size = int(row[hslbar_col])  # 使用每行的hslbar值作为窗口大小

        rolling_data = df[gappow_col].iloc[max(0, row.name - window_size + 1):row.name + 1]  # 获取时间窗口内的数据
        return rolling_data.mean()

    def calculate_msecma(row, suffix):
        msecma_col = f'msecma{suffix}'
        hslbar_col = f'hslbar{suffix}'

        N = int(row[hslbar_col])  # 使用每行的hslbar值作为窗口大小

        msecma_data = df[msecma_col].iloc[max(0, row.name - N + 1):row.name + 1]
        result = msecma_data.sum()
        return result

    def calculate_cmmse_grow(row, suffix):
        #cmmse_grow12 :IF(MSE12 >MA(MSE12 ,HSLBAR12 /1) OR MSE12 >MA(MSE12 ,HSLBAR12 /4),1,0) nodraw;
        #cmmse_grow75 :IF(MSE75 >MA(MSE75 ,HSLBAR75 /2) OR MSE75 >MA(MSE75 ,HSLBAR75 /4),1,0) nodraw;

        # 计算增波类型的指标时，需要和t2或者t4的均值比较。需要用到的均值窗口 ma_window2，ma_window4。
        # 并且ma_window2需要根据后缀值动态确定。
        # 根据后缀值动态确定除数
        if suffix in hsl_percent1:
            divisor = 1
        else:
            divisor = 2

        mse_col = f'mse{suffix}'
        hslbar_col = f'hslbar{suffix}'

        window_t2 = int(row[hslbar_col]/4)
        window_t4 = int(row[hslbar_col]/divisor)  # 使用每行的hslbar值作为窗口大小

        # 获取时间窗口内的数据
        mse_t2 = df[mse_col].iloc[max(0, row.name - window_t2 + 1):row.name + 1]  # 获取时间窗口内的数据
        mse_t4 = df[mse_col].iloc[max(0, row.name - window_t4 + 1):row.name + 1]
        ma_mse_t2 = mse_t2.mean()
        ma_mse_t4 = mse_t4.mean()


        condition = (row[mse_col] > ma_mse_t2) | (row[mse_col] > ma_mse_t4)

        int_condition = int(condition)

        return int_condition

    #入口
    for suffix in hsl_percent:
        cm_col = f'cm{suffix}'
        hslbar_col = f'hslbar{suffix}'

        #新的列
        cmgap_col = f'cmgap{suffix}'
        
        cmcma_col = f'cmcma{suffix}'
        cmcma_curv_col = f'cmcma_curv{suffix}'
        
        gappow_col = f'gappow{suffix}'
        mse_col = f'mse{suffix}'

        msecma_col = f'msecma{suffix}'
        msecma_curv_col = f'msecma_curv{suffix}'
        
        cmmse_grow_col = f'cmmse_grow{suffix}'
        cmmse_curv_col = f'cmmse_curv{suffix}'


        # 计算增波类型的指标时，需要和t2或者t4的均值比较。需要用到的均值窗口 ma_window2，ma_window4。
        # 并且ma_window2需要根据后缀值动态确定。
        # 根据后缀值动态确定除数
        if suffix in hsl_percent1:
            divisor = 1
        else:
            divisor = 2

        ma_window2 = round(df[hslbar_col] / divisor)
        ma_window4 = round(df[hslbar_col]/4)


        # 计算cmgap
        # 通达信：CMGAP12 :=BV-CM12;
        df[cmgap_col] = df['bv'] - df[cm_col]


        # 计算带符号的CMCMA 也就是SUM(cmagap),
        # 通达信指标：RATE12 :=LARGE*SUM(CMAGAP12 ,HSLBAR12  )/(MA(BV,5)*HSLBAR12  );
        df[cmcma_col] = df.apply(calculate_cmcma, axis=1, args=(suffix,))

        # 计算CMCMA的边际变化
        # cmcma_curv12 :ma(cmcma12 -ref(cmcma12 ,1),5);
        large2 = 100
        df[cmcma_curv_col] = large2*(df[cmcma_col] - df[cmcma_col].shift(1)).rolling(window=maperiod, min_periods=1).mean()



        # 计算cmagap的平方
        # 通达信：GAPPOW12 :=POW(CMGAP12 ,2);
        df[gappow_col] = df[cmgap_col] ** 2

        # 计算单点MSE，
        # 通达信：MSE12 :MA(GAPPOW12 ,HSLBAR12 );
        df[mse_col] = df.apply(calculate_mse, axis=1, args=(suffix,))


        # 计算带符号的MSECMA, 也就是SUM(MSE),
        # 通达信指标：SUMVALUE12 :SUM(GAPPOW12 *SIGN(CMAGAP12 ),HSLBAR12 );
        df[msecma_col] = df[gappow_col] * np.sign(df[cmgap_col])
        df[msecma_col] = df.apply(calculate_msecma, axis=1, args=(suffix,))


        # 计算MSECMA的变化曲率
        # msecma_curv12 :ma(msecma12 -ref(msecma12 ,1),5);
        df[msecma_curv_col] = (df[msecma_col] - df[msecma_col].shift(1)).rolling(window=maperiod, min_periods=1).mean()


        #计算cmmse_grow 增波
        #cmmse_grow12 :IF(MSE12 >MA(MSE12 ,HSLBAR12 /1) OR MSE12 >MA(MSE12 ,HSLBAR12 /4),1,0) nodraw;
        #cmmse_grow75 :IF(MSE75 >MA(MSE75 ,HSLBAR75 /2) OR MSE75 >MA(MSE75 ,HSLBAR75 /4),1,0) nodraw;
        df[cmmse_grow_col] = df.apply(calculate_cmmse_grow, axis=1, args=(suffix,))

        #计算MSE的变化曲率
        #通达信：cmmse_curv12 :MA(MSE12 -REF(MSE12 ,1),5)
        df[cmmse_curv_col] = df[mse_col] - df[mse_col].shift(1)
        df[cmmse_curv_col] = df[cmmse_curv_col].rolling(window=maperiod, min_periods=1).mean()

    #~for

    #调整列的顺序
    #df = adjust_column(df)

    collist = ['cmgap','cmcma','cmcma_curv', 'gappow', 'mse', 'cmcma','cmcma_curv','cmmse_grow','cmmse_curv']
    indexlist = [hsl_percent, hsl_percent, hsl_percent,hsl_percent, hsl_percent, hsl_percent, hsl_percent]

    #拼接列名前缀和序号，生成两个列表，
    # 生成调整后的列名列表
    adjust_collist = []
    for col_prefix, index_range in zip(collist, indexlist):
        for index in index_range:
            adjust_collist.append(f'{col_prefix}{index}')

    df = adjust_column2(df,adjust_collist)

    return df



#计算 gblw 等指标
def cal_gblw(df):
    print('计算指标 fcrate,ma')

    # 计算估算标准差
    def calculate_std(row,mx,jx):

        # 获取需要计算标准差的数据
        #如果在创建数据帧时没有显式指定行索引名称，则row.name将返回该行在数据帧中的位置索引。
        #切片操作是左闭右开的，也就是说包含起始索引的行，但不包含结束索引的行，
        # 例如，第一行的row.name值为0，第二行的row.name值为1，以此类推。
        data = df['close'].iloc[max(0, row.name - mx + 1):row.name + 1]


        # 计算标准差
        # 添加条件检查数据长度是否小于 mx
        if len(data) < mx:
            estimated_std = None  # 或者设置为其他你认为合适的值
        else:
            # data.std() 使用 ddof=0，表示计算总体标准差，而 data.std(ddof=1) 表示计算估算标准差。
            estimated_std = data.std(ddof=1)
        return estimated_std

    # ------------- 流程入口 -------------------
    '''
    通过使用 zip() 函数，可以同时迭代两个可迭代对象，并按索引进行配对。
    range(1, 10) 创建了一个范围从1到9的整数序列。这是因为 range() 函数生成的序列是左闭右开区间，即包含起始值1，但不包含结束值10
    例如，如果 periods 是一个包含10个元素的列表，那么在每次循环迭代时，suffix 将取值为 1, 2, 3, ..., 9，
    而 m_period 将分别取 periods 列表中索引位置为 0 到 8 的元素。
    '''
    #计算fcrate
    for mx,jx in zip(m_list,j_list):

        fcrate_col = f'fcrate{jx}'
        df[fcrate_col] = df.apply(calculate_std, axis=1, args=(mx,jx))

        df[f'ma{jx}'] = df['close'].rolling(window=mx).mean()


    return  df


'''
计算最小变动价差
    一般来说，最小变动价差，大概是价格的千分之二到万分之一左右。
    但实际变化的最小的价差，有的品种会大于最小变动价差。

    MINRISE表示实际变化的最小的价差比例，后面要加百分号        
    这里的LARGE可以设为1，，但为了能够显示出足够的精度，因此都乘以1万
    
    这里和通达信不同，简化处理，不计算base_rise,
    base_rise = large * mindiff / df['close']
    md = min(max(base_rise, min_rise), max_rise) * granu_rate * mdratio / 10
'''
#计算gap,gaprate,gaptype,fff
def cal_gaprate(df):
    print('计算指标 gap,gaprate')

    # 参数
    large = 10000
    mindiff = getMindiff('')
    minrise = large * 0.0002
    maxrise = large * 0.0005
    mdratio = 10

    #根据gaprate，计算强度类型gaptype
    #第二个参数rate，是不同尺度的放大系数
    def calculate_gaptype(gaprate, rate,minrise,maxrise,close):

        baserise = large * mindiff / close

        granu_rate = md_granu_mapping.get(granu, 2)  # 默认值为2
        md = round(min(max(baserise, minrise), maxrise)*granu_rate*mdratio / 10,1)

        #print('md:', md)

        if abs(gaprate) >= 2.5 * rate * md:
            type = 3
        elif abs(gaprate) >= 1.7 * rate * md:
            type = 2
        elif abs(gaprate) >= rate * md:
            type = 1
        else:
            type = 0

        gaptype = type*np.sign(gaprate)

        return gaptype

    # ------------- 流程入口 -------------------


    # 计算md时，对不同的粒度图，进行调节
    md_granu_mapping = {
        '15s': 1,
        '1m': 1,
        '5m': 2,
        '15m': 4,
        '30m': 6,
        '60m': 8,
        '1d': 10,
        '1w': 20,
    }

    # 计算gaptype时，在不同的尺度上的放大系数，
    mapping1 = {
        1: 4,
        2: 5,
        3: 6,
        4: 7,
        5: 8,
        6: 9,
        7: 10,
        8: 11,
        9: 12,
    }

    # 计算gap,gaprate
    for mx, jx in zip(m_list, j_list):
        df[f'gap{jx}'] = large*(df['close'] - df['close'].shift(mx))
        df[f'gaprate{jx}'] = large * (df['close'] - df['close'].shift(mx)) / df['close']


    # granu_rate = md_granu_mapping.get(granu, 2) #默认值为2
    # md = min((min_rise+max_rise)/2,mindiff*2) * granu_rate * mdratio / 10
    # print('md:',md)

    # 计算 gaptype
    for j in j_list:
         df[f'gaptype{j}'] = df.apply(lambda row: calculate_gaptype(row[f'gaprate{j}'], mapping1[j], minrise, maxrise, row['close']), axis=1)


    return df


def get_used_data(df):

    createfile_mse = 0
    createfile_gaptype = 1
    createfile_cmcma = 0

    common_cols = ['date','close']

    indexrange = np.arange(1, 10) #1-9

    #产生数据文件1
    if createfile_mse == 1:

        prefixlist = ['cm','mse','cmmse_grow','cmmse_curv']
        indexlist = [hsl_percent, hsl_percent,hsl_percent,hsl_percent,hsl_percent]

        collist = copy.deepcopy(common_cols)
        for prefix, index_range in zip(prefixlist, indexlist):
            for index in index_range:
                collist.append(f'{prefix}{index}')

        new_df = df[collist]

        filename = f'{data_maindir}{subdir}/{commodity}_{granu}_{startdate}_{enddate}_cmcma.csv'
        new_df.to_csv(filename, float_format='%.3f', index=False)

    #产生数据文件2
    if createfile_gaptype == 1:

        prefixlist = ['fcrate','gap','gaprate']
        indexlist = [indexrange, indexrange]

        collist = copy.deepcopy(common_cols)
        for prefix, index_range in zip(prefixlist, indexlist):
            for index in index_range:
                collist.append(f'{prefix}{index}')

        new_df = df[collist]

        filename = f'{data_maindir}{subdir}/{commodity}_{granu}_{startdate}_{enddate}_cmcma.csv'
        new_df.to_csv(filename, float_format='%.3f', index=False)

    #产生数据文件3
    if createfile_cmcma == 1:

        prefixlist = ['cm','cmgap',]
        indexlist = [hsl_percent, hsl_percent]

        collist = copy.deepcopy(common_cols)
        for prefix, index_range in zip(prefixlist, indexlist):
            for index in index_range:
                collist.append(f'{prefix}{index}')

        new_df = df[collist]

        filename = f'{data_maindir}{subdir}/{commodity}_{granu}_{startdate}_{enddate}_cmcma.csv'
        new_df.to_csv(filename, float_format='%.3f', index=False)


#---------------------主流程 --------------------


need_get_basic_data = 0
need_cal_hslbar = 0
need_cal_cmline = 0
need_cal_cmgap = 0
need_cal_gblw = 0
need_getused_data = 1

always_save_csvfile = 1
always_readfrom_csvfile = 1

#参数：商品和清洗数据的日期
commodity = 'RBL9'

startdate = '2021-09-01'
enddate = '2023-05-31'

data_maindir = 'kline/'
subdir = 'test2'

#只含有价格、成交量、持仓量的数据
'''
basic_data_file = 'kline/test1/RBL9_5M_202010_202310_basic_data.csv'

file2 = 'kline/test1/RBL9_5M_2023-08-01_2023-10-31_v2.csv'
file3 = 'kline/test1/RBL9_5M_2023-08-01_2023-10-31_v3.csv'
file4 = 'kline/test1/RBL9_5M_2023-08-01_2023-10-31_v4.csv'
file5 = 'kline/test1/RBL9_5M_2023-08-01_2023-10-31_v5.csv'
file6 = 'kline/test1/RBL9_5M_2023-08-01_2023-10-31_v6.csv'
'''

basic_data_file = f'{data_maindir}/{commodity}_{granu}_202010_202310_src_v1.csv'

file2 = f'{data_maindir}{subdir}/{commodity}_{granu}_{startdate}_{enddate}_v2.csv'
file3 = f'{data_maindir}{subdir}/{commodity}_{granu}_{startdate}_{enddate}_v3.csv'
file4 = f'{data_maindir}{subdir}/{commodity}_{granu}_{startdate}_{enddate}_v4.csv'
file5 = f'{data_maindir}{subdir}/{commodity}_{granu}_{startdate}_{enddate}_v5.csv'
file6 = f'{data_maindir}{subdir}/{commodity}_{granu}_{startdate}_{enddate}_v6.csv'


#把进行训练需要使用的列，筛选出来放到数据文件里。不是所有的指标列都要用到
#used_data_file = 'kline/test2/RBL9_5M_{startdate}_{enddate}_used_data.csv'

# 从源数据文件中读取数据，选择需要的列，需要的时间区间
if need_get_basic_data==1:
    df = pd.read_csv(basic_data_file, header=0)
    df.columns = df.columns.str.lower() #列名改成小写

    needcols = ['date','open','high','low','close','vol'] #'ccvol'


    df = read_train_datafile(df,needcols,startdate,enddate)

    # 根据开始和结束日期生成需要替换的目标日期字符串
    date_range_str = f"{args.train_startdate}_{args.train_enddate}"

    # 修改file2的文件名。检查 file2 中是否包含日期范围字符串，并进行替换
    if re.search(r"\d{6}_\d{6}", file2):
        new_file2 = re.sub(r"\d{6}_\d{6}", date_range_str, file2)
    else:
        new_file2 = file2

    if always_save_csvfile==1:
        df.to_csv(new_file2, float_format='%.3f', index=False)

#计算指标，bv,myhsl,hslbar
if need_cal_hslbar==1:
    if always_readfrom_csvfile == 1:
        df = pd.read_csv(file2, header=0)

    df = cal_hslbar(file2,file3)

    if always_save_csvfile == 1:
        df.to_csv(file3, float_format='%.3f', index=False)

#计算筹码线cm12-cm150
if need_cal_cmline==1:
    if always_readfrom_csvfile == 1:
        df = pd.read_csv(file3, header=0)

    df = cal_cmline(df)

    if always_save_csvfile == 1:
        df.to_csv(file4, float_format='%.3f', index=False)


#计算cmgap等指标
if need_cal_cmgap==1:

    if always_readfrom_csvfile == 1:
        df = pd.read_csv(file4, header=0)

    df = cal_cmgap(df)

    if always_save_csvfile == 1:
        df.to_csv(file5, float_format='%.3f', index=False)

#计算 gblw,fff,fcrate,gaprate等指标
if need_cal_gblw==1:

    if always_readfrom_csvfile == 1:
        df = pd.read_csv(file5, header=0)

    df = cal_gblw(df)

    df = cal_gaprate(df)

    #调整列的顺序
    indexrange = np.arange(1, 10) #1-9
    collist = ['fcrate', 'ma', 'gap','gaprate', 'gaptype']
    indexlist = [indexrange, indexrange, indexrange,indexrange, indexrange]

    #拼接列名前缀和序号，生成两个列表，
    # 生成调整后的列名列表
    adjust_collist = []
    for col_prefix, index_range in zip(collist, indexlist):
        for index in index_range:
            adjust_collist.append(f'{col_prefix}{index}')

    df = adjust_column2(df,adjust_collist)


    if always_save_csvfile == 1:
        df.to_csv(file6, float_format='%.3f', index=False)

#从大表中选出需要的列，放入最终的数据文件
if need_getused_data==1:

    if always_readfrom_csvfile == 1:
        df = pd.read_csv(file6, header=0)

    #print(df.columns.to_list())
    get_used_data(df)


    # if always_save_csvfile == 1:
    #     used_data_df.to_csv(used_data_file, float_format='%.3f', index=False)