# Research version derived from Informer2020 (https://github.com/zhouhaoyi/Informer2020).
# This file is part of the modified 2023 research implementation; see LICENSE.
import numpy as np
import torch

'''我：
1、这段代码是一个调整学习率的函数。根据输入的参数和当前的训练轮数(epoch)，它会根据不同的调整策略来更新优化器(optimizer)中的学习率(lr)。

如果args.lradj的取值为'type1'，则采用第一种调整策略。
在这种策略下，学习率按照指数衰减的方式进行更新。具体地说，每过一轮(epoch)，学习率会变为原来的一半(0.5倍)。这个更新规则可以通过以下公式表示：
lr = args.learning_rate * (0.5 ** ((epoch-1) // 1))

在代码中，lr_adjust是一个字典，其中键是epoch值，值是计算得到的调整后的学习率。
这里使用了指数衰减的方式来调整学习率。每经过一定的epoch值，学习率就会减半。
具体的衰减策略可以根据实际情况进行修改，例如可以改变衰减因子、衰减的间隔等。

如果args.lradj的取值为'type2'，则采用第二种调整策略。
在这种策略下，学习率会在特定的轮数(epoch)时发生变化，而其他轮数保持不变。
具体来说，当epoch等于2、4、6、8、10、15或20时，学习率会依次更新为5e-5、1e-5、5e-6、1e-6、5e-7、1e-7和5e-8。
其余轮数的学习率保持不变。

2、无论采用哪种调整策略，只要当前的训练轮数(epoch)存在于lr_adjust字典的键中，就会将对应的学习率设置给优化器中的参数组(optimizer.param_groups)。
通过循环遍历每个参数组(param_group)，将其中的'lr'键更新为新的学习率(lr)。

optimizer.param_groups是一个包含了优化器中所有参数组的列表。
每个参数组是一个字典，包含了该组参数的一些属性和状态信息，例如学习率、权重衰减系数等。
通常情况下，优化器可以用于更新模型中的各个参数。对于大多数深度学习框架来说，一个模型可能有多个参数组，每个参数组可以具有不同的学习率或其他优化策略。
这种设计的好处是可以对不同的参数组采取不同的操作，以更好地优化模型。

通过访问optimizer.param_groups，你可以查看每个参数组的属性和状态信息，可以检查学习率、权重衰减系数等。
你还可以使用这个列表来进行一些自定义操作，比如设置不同的学习率、调整权重衰减系数等。

3、最后，函数会打印出更新后的学习率。

4、这里的参数epoch,是外部传入的epoch_count
'''
def adjust_learning_rate(optimizer, epoch, args):
    # lr = args.learning_rate * (0.2 ** (epoch // 2))
    if args.lradj=='type1':
        lr_adjust = {epoch: args.learning_rate * (0.5 ** ((epoch-1) // 1))}

    elif args.lradj=='type2':
        lr_adjust = {
            2: 5e-5, 4: 1e-5, 6: 5e-6, 8: 1e-6, 
            10: 5e-7, 15: 1e-7, 20: 5e-8
        }
    if epoch in lr_adjust.keys():
        lr = lr_adjust[epoch]
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        print('Updating learning rate to {}'.format(lr))

'''早停是一种用于防止过拟合的技术，它会在训练模型时监视验证集的性能，并在性能不再提高时停止训练，以避免过多拟合训练数据。
patience：这是一个表示容忍多少个周期（epochs）验证性能没有提高的参数。
如果在连续patience个周期中验证性能没有改善，早停将触发停止训练。这有助于避免过度拟合。

verbose：这是一个用于控制输出信息的参数，通常是一个布尔值。
如果设置为True，它可能会在每个周期结束时输出有关早停的信息，例如在哪个周期触发了早停。
'''
class EarlyStopping:
    def __init__(self, patience=7, verbose=False, delta=0):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.delta = delta

    #__call__()函数是一个特殊方法（special method），也称为调用运算符重载方法。
    # 当一个对象被当作函数进行调用时，Python会自动调用该对象的__call__()方法。
    def __call__(self, val_loss, model, path):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)

        #如果新的分值，比已有的最佳分值要小，并且连续多次（patience），则停止训练
        elif score < self.best_score + self.delta:
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, path):
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        torch.save(model.state_dict(), path+'/'+'checkpoint.pth')
        self.val_loss_min = val_loss

class dotdict(dict):
    """dot.notation access to dictionary attributes"""
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__

class StandardScaler():
    def __init__(self):
        self.mean = 0.
        self.std = 1.
    
    def fit(self, data):
        self.mean = data.mean(0)
        self.std = data.std(0)

    def transform(self, data):
        mean = torch.from_numpy(self.mean).type_as(data).to(data.device) if torch.is_tensor(data) else self.mean
        std = torch.from_numpy(self.std).type_as(data).to(data.device) if torch.is_tensor(data) else self.std
        return (data - mean) / std

    def inverse_transform(self, data):
        mean = torch.from_numpy(self.mean).type_as(data).to(data.device) if torch.is_tensor(data) else self.mean
        std = torch.from_numpy(self.std).type_as(data).to(data.device) if torch.is_tensor(data) else self.std
        if data.shape[-1] != mean.shape[-1]:
            mean = mean[-1:]
            std = std[-1:]
        return (data * std) + mean