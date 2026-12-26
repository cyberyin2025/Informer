# Research version derived from Informer2020 (https://github.com/zhouhaoyi/Informer2020).
# This file is part of the modified 2023 research implementation; see LICENSE.
from typing import List

import numpy as np
import pandas as pd
from pandas.tseries import offsets
from pandas.tseries.frequencies import to_offset

# 9/22 数据文件里，日期名称必须是date

class TimeFeature:
    def __init__(self):
        pass

    def __call__(self, index: pd.DatetimeIndex) -> np.ndarray:
        pass

    def __repr__(self):
        return self.__class__.__name__ + "()"

class SecondOfMinute(TimeFeature):
    """Minute of hour encoded as value between [-0.5, 0.5]"""
    def __call__(self, index: pd.DatetimeIndex) -> np.ndarray:
        return index.second / 59.0 - 0.5

class MinuteOfHour(TimeFeature):
    """Minute of hour encoded as value between [-0.5, 0.5]"""
    def __call__(self, index: pd.DatetimeIndex) -> np.ndarray:
        return index.minute / 59.0 - 0.5

class HourOfDay(TimeFeature):
    """Hour of day encoded as value between [-0.5, 0.5]"""
    def __call__(self, index: pd.DatetimeIndex) -> np.ndarray:
        return index.hour / 23.0 - 0.5

class DayOfWeek(TimeFeature):
    """Hour of day encoded as value between [-0.5, 0.5]"""
    def __call__(self, index: pd.DatetimeIndex) -> np.ndarray:
        return index.dayofweek / 6.0 - 0.5

class DayOfMonth(TimeFeature):
    """Day of month encoded as value between [-0.5, 0.5]"""
    def __call__(self, index: pd.DatetimeIndex) -> np.ndarray:
        return (index.day - 1) / 30.0 - 0.5

class DayOfYear(TimeFeature):
    """Day of year encoded as value between [-0.5, 0.5]"""
    def __call__(self, index: pd.DatetimeIndex) -> np.ndarray:
        return (index.dayofyear - 1) / 365.0 - 0.5

class MonthOfYear(TimeFeature):
    """Month of year encoded as value between [-0.5, 0.5]"""
    def __call__(self, index: pd.DatetimeIndex) -> np.ndarray:
        return (index.month - 1) / 11.0 - 0.5

class WeekOfYear(TimeFeature):
    """Week of year encoded as value between [-0.5, 0.5]"""
    def __call__(self, index: pd.DatetimeIndex) -> np.ndarray:
        return (index.week - 1) / 52.0 - 0.5

def time_features_from_frequency_str(freq_str: str) -> List[TimeFeature]:
    """
    Returns a list of time features that will be appropriate for the given frequency string.
    Parameters
    ----------
    freq_str
        Frequency string of the form [multiple][granularity] such as "12H", "5min", "1D" etc.
    """

    features_by_offsets = {
        offsets.YearEnd: [],
        offsets.QuarterEnd: [MonthOfYear],
        offsets.MonthEnd: [MonthOfYear],
        offsets.Week: [DayOfMonth, WeekOfYear],
        offsets.Day: [DayOfWeek, DayOfMonth, DayOfYear],
        offsets.BusinessDay: [DayOfWeek, DayOfMonth, DayOfYear],
        offsets.Hour: [HourOfDay, DayOfWeek, DayOfMonth, DayOfYear],
        offsets.Minute: [
            MinuteOfHour,
            HourOfDay,
            DayOfWeek,
            DayOfMonth,
            DayOfYear,
        ],
        offsets.Second: [
            SecondOfMinute,
            MinuteOfHour,
            HourOfDay,
            DayOfWeek,
            DayOfMonth,
            DayOfYear,
        ],
    }

    offset = to_offset(freq_str)

    for offset_type, feature_classes in features_by_offsets.items():
        if isinstance(offset, offset_type):
            return [cls() for cls in feature_classes]

    supported_freq_msg = f"""
    Unsupported frequency {freq_str}
    The following frequencies are supported:
        Y   - yearly
            alias: A
        M   - monthly
        W   - weekly
        D   - daily
        B   - business days
        H   - hourly
        T   - minutely
            alias: min
        S   - secondly
    """
    raise RuntimeError(supported_freq_msg)

def time_features(dates, timeenc=1, freq='h'):
    """
    > `time_features` takes in a `dates` dataframe with a 'dates' column and extracts the date down to `freq` where freq can be any of the following if `timeenc` is 0: 
    > * m - [month]
    > * w - [month]
    > * d - [month, day, weekday]
    > * b - [month, day, weekday]
    > * h - [month, day, weekday, hour]
    > * t - [month, day, weekday, hour, *minute]
    > 
    > If `timeenc` is 1, a similar, but different list of `freq` values are supported (all encoded between [-0.5 and 0.5]): 
    > * Q - [month]
    > * M - [month]
    > * W - [Day of month, week of year]
    > * D - [Day of week, day of month, day of year]
    > * B - [Day of week, day of month, day of year]
    > * H - [Hour of day, day of week, day of month, day of year]
    > * T - [Minute of hour*, hour of day, day of week, day of month, day of year]
    > * S - [Second of minute, minute of hour, hour of day, day of week, day of month, day of year]

    *minute returns a number from 0-3 corresponding to the 15 minute period it falls into.
    """
    #我：目前好像没有对秒进行建模
    if timeenc==0:
        dates['month'] = dates.date.apply(lambda row:row.month,1)
        dates['day'] = dates.date.apply(lambda row:row.day,1)
        dates['weekday'] = dates.date.apply(lambda row:row.weekday(),1)
        dates['hour'] = dates.date.apply(lambda row:row.hour,1)
        dates['minute'] = dates.date.apply(lambda row:row.minute,1)
        dates['minute'] = dates.minute.map(lambda x:x//15)
        freq_map = {
            'y':[],'m':['month'],'w':['month'],'d':['month','day','weekday'],
            'b':['month','day','weekday'],'h':['month','day','weekday','hour'],
            't':['month','day','weekday','hour','minute'],
        }
        return dates[freq_map[freq.lower()]].values
    if timeenc==1:
        ''' wo:
        [feat(dates) for feat in time_features_from_frequency_str(freq)]：这是一个列表推导式，
        它会对从time_features_from_frequency_str(freq)返回的特征函数进行迭代。
        对于每个特征函数feat，它将dates作为输入参数，并将特征函数应用于日期数据。这将生成一系列特征值。

        np.vstack(...)：这一行代码使用NumPy的np.vstack函数将生成的特征值堆叠成一个垂直的NumPy数组，使得每行代表一个时间点，每列代表一种特征。
        
        transpose(1,0)：最后，使用transpose函数对数组进行转置，将行和列进行交换，以便使得每行代表一个特征，每列代表一个时间点。
        
        总的来说，这段代码的作用是将原始日期数据转换为日期时间类型，然后针对给定的时间序列频率(freq)，应用一组特征函数来提取与时间相关的特征
        最后，将这些特征值堆叠成一个NumPy数组并进行转置，以便用于时间序列分析或机器学习建模。
        这种操作通常有助于将时间信息编码为模型可以理解的特征，从而提高模型的性能。
        '''
        # dates的类型：pandas.core.indexes.datetimes.DatetimeIndex
        dates = pd.to_datetime(dates.date.values)

        '''
        a= [MinuteOfHour(), HourOfDay(), DayOfWeek(), DayOfMonth(), DayOfYear()],list类型
        
        type(a)
        Out[2]: list
        
        type(a[0])
        Out[3]: utils.timefeatures.MinuteOfHour
        '''
        a = time_features_from_frequency_str(freq)

        '''
        b是list类型，(5,1000)，数据源一共1000条数据。
        
        Out[21]: 
        array([[-0.41525424, -0.33050847, -0.24576271, ...,  0.1779661 ,
                 0.26271186,  0.34745763],
               [-0.02173913, -0.02173913, -0.02173913, ..., -0.10869565,
                -0.10869565, -0.10869565],
        '''
        b = np.vstack([feat(dates) for feat in a])

        '''
        c 是array类型，(1000,5)
        array([[-0.41525424, -0.02173913, -0.16666667,  0.43333333, -0.26164384],
       [-0.33050847, -0.02173913, -0.16666667,  0.43333333, -0.26164384],
       [-0.24576271, -0.02173913, -0.16666667,  0.43333333, -0.26164384],
       ...,
       [ 0.26271186, -0.10869565,  0.        ,  0.13333333, -0.20136986],
       [ 0.34745763, -0.10869565,  0.        ,  0.13333333, -0.20136986]])
        '''
        c = b.transpose(1,0)

        return c

        # 9/22 return np.vstack([feat(dates) for feat in time_features_from_frequency_str(freq)]).transpose(1,0)
