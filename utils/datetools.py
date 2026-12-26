# Research version derived from Informer2020 (https://github.com/zhouhaoyi/Informer2020).
# This file is part of the modified 2023 research implementation; see LICENSE.
import pandas as pd

def convert_to_datetime(date_series):
    for date_str in date_series:
        try:
            # 尝试使用第一种日期格式
            date_format = '%Y/%m/%d-%H:%M'
            datetime_obj = pd.to_datetime(date_str, format=date_format)
            return datetime_obj
        except ValueError:
            pass

        try:
            # 尝试使用第二种日期格式
            date_format = '%Y-%m-%d %H:%M:%S'
            datetime_obj = pd.to_datetime(date_str, format=date_format)
            return datetime_obj
        except ValueError:
            pass

    # 如果无法匹配任何格式，返回None或者自定义值
    return None

# 示例用法
date_series = ['2023/03/29-14:55', '2016-07-02 15:00:00']
result = convert_to_datetime(date_series)
print(result)