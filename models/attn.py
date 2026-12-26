# Research version derived from Informer2020 (https://github.com/zhouhaoyi/Informer2020).
# This file is part of the modified 2023 research implementation; see LICENSE.
import torch
import torch.nn as nn
import torch.nn.functional as F

import numpy as np

from math import sqrt
from utils.masking import TriangularCausalMask, ProbMask

class FullAttention(nn.Module):
    '''
    factor：一个整数，用于计算注意力的复杂度参数（默认为 5）。
    scale：一个可选的缩放因子，用于缩放注意力分数，如果为 None，则会自动计算（默认为 None）。
    '''
    def __init__(self, mask_flag=True, factor=5, scale=None, attention_dropout=0.1, output_attention=False):
        super(FullAttention, self).__init__()
        self.scale = scale
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)
        
    def forward(self, queries, keys, values, attn_mask):
        #我：？？
        # E 表示查询向量的维度。
        # L 表示查询序列的长度
        # S 表示V的序列长度。
        # D 表示值向量的维度。
        B, L, H, E = queries.shape
        _, S, _, D = values.shape
        scale = self.scale or 1./sqrt(E)

        '''
        torch.einsum 是一种灵活的张量运算方法，它允许您指定张量的乘法和求和操作的具体方式。
        它的第一个参数是一个字符串，称为 Einstein 表示法（Einstein Notation），用于描述张量运算的规则。
        
        两个输入张量：queries和keys维度分别为(b, l, h, e)和(b, s, h, e)，
        其中b表示批量大小，l、s分别表示Q和K序列长度，h表示头数，e表示Q和K向量的维度。
        
        这个操作的目标是计算一个三维的张量scores，其维度为(b, h, l, s)。
        具体来说，它是通过将queries与keys的点积运算得到的，即每个query都与所有key进行点积得到一个新的向量，
        然后将这些新的向量展平成一维向量并拼接起来形成一个矩阵，最后再将此矩阵转置并与原始的keys相乘以获得最终的scores。
        
        需要注意的是，这里的"blhe, bshe->bhls"是一个特殊的表达式，它描述了在运行einsum时应该遵循的计算顺序。
        具体而言，'blhe'表示首先沿着batch dimension (b), then length dimension (l), and finally head dimension (h) 和 embedding dimension (e) 对queries进行降维；
        而 'bshe'则表示先沿着 batch dimension (b), then sequence dimension (s), 最后head dimension (h) 和 embedding dimension (e) 对keys进行升维。
        这样就能确保最终的结果具有正确的维度结构。        
        '''
        scores = torch.einsum("blhe,bshe->bhls", queries, keys)

        '''
        如果 mask_flag 为 True，并且没有提供自定义的 attn_mask，则使用 TriangularCausalMask 函数生成一个三角形的注意力掩码，
        并将其应用于 scores，以确保未来的位置不会影响当前位置的注意力分数。
        注意力分数中被掩盖的位置会被设置为负无穷（-np.inf）。
        
        TriangularCausalMask类的构造函数接受这三个参数，然后根据给定的参数生成一个形状为(batch_size, seq_length, seq_length)的二值掩码。
        在生成的掩码中，主对角线以下的元素全为0，表示当前位置不能关注到自身及之后的位置；
        主对角线以上的元素全为1，表示当前位置可以关注到之前的位置。这样就实现了从左到右的顺序处理序列的目的。
        
        attn_mask.mask是一个二值掩码，其中值为1的地方表示该位置是可以关注的，值为0的地方表示该位置是不能关注的。
        因此，当我们用masked_fill()函数将attn_mask.mask与scores进行元素级别的乘法运算后，
        scores中被attn_mask.mask标记为0的部分就会被填充为-np.inf。
        这样做的目的是为了在后续的softmax操作中，使得不能被关注的位置的分数被归一化为0，从而避免对这些位置的过度关注。
        '''
        if self.mask_flag:
            if attn_mask is None:
                attn_mask = TriangularCausalMask(B, L, device=queries.device)

            scores.masked_fill_(attn_mask.mask, -np.inf)

        #应用 dropout 到缩放后的注意力分数，并计算 softmax，以获得标准化的注意力权重矩阵 A。
        #使用 A 来加权值张量 values，得到上下文张量 V。
        A = self.dropout(torch.softmax(scale * scores, dim=-1))
        V = torch.einsum("bhls,bshd->blhd", A, values)
        
        if self.output_attention:
            return (V.contiguous(), A)
        else:
            return (V.contiguous(), None)

class ProbAttention(nn.Module):
    def __init__(self, mask_flag=True, factor=5, scale=None, attention_dropout=0.1, output_attention=False):
        super(ProbAttention, self).__init__()
        self.factor = factor    #我：用于确定采样的因子，默认为5，影响采样的数量。
        self.scale = scale      #用于缩放注意力分数的比例，默认为None，可以手动设置。如果不指定，将使用默认值1/sqrt(D)，其中D是查询（query）向量的维度。
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)

    #我：这个方法用于计算采样后的查询-键（Q-K）注意力分数，以及选择Top-k查询的索引。
    #sample_k,采样的键数量
    #n_top（Top-k查询数量）。
    def _prob_QK(self, Q, K, sample_k, n_top): # n_top: c*ln(L_q)
        # Q [B, H, L, D]

        #这两行代码分别获取键向量 K 和查询向量 Q 的维度信息。B 表示批量大小（batch size），H 表示头数（注意力头数），
        #L_K 和 L_Q 分别表示键和查询的序列长度，E 表示每个向量的维度。
        B, H, L_K, E = K.shape
        _, _, L_Q, _ = Q.shape

        # calculate the sampled Q_K
        '''
        这行代码将键向量 K 扩展为 K_expand，以便与查询向量 Q 进行匹配。它的维度变为 (B, H, L_Q, L_K, E)。
        
        unsqueeze 的作用是对张量进行维度扩展。K 代表一个张量，unsqueeze(-3) 表示在倒数第三个维度上增加一个新的维度
        expand表示对张量进行扩展操作，通过在不同的维度上复制元素，使得张量的形状与指定的目标形状 (B, H, L_Q, L_K, E) 一致。
        '''
        K_expand = K.unsqueeze(-3).expand(B, H, L_Q, L_K, E)

        '''
        随机生成采样的索引 index_sample，它的形状是 (L_Q, sample_k)，其中 L_Q 表示查询的序列长度，sample_k 是采样的键的数量。
        也就是，L_Q 是生成张量的行数，sample_k 是生成张量的列数。        
        torch.randint 函数用于生成指定范围内的随机整数张量。它的第一个参数是上界，表示生成的随机整数不会超过该值；而第二个参数是生成张量的形状。
        L_K 是上界值，表示生成的随机整数不会超过 L_K-1
        '''
        index_sample = torch.randint(L_K, (L_Q, sample_k)) # real U = U_part(factor*ln(L_k))*L_q

        #使用生成的随机索引 index_sample 从 K_expand 中选择采样的键向量，并将它们存储在 K_sample 中。
        # K_sample 的形状为 (B, H, L_Q, sample_k, E)。
        K_sample = K_expand[:, :, torch.arange(L_Q).unsqueeze(1), index_sample, :]

        '''
        计算采样的查询-键注意力分数 Q_K_sample。它首先将查询向量 Q 扩展维度，然后执行点积操作，
        最后压缩维度，得到形状为 (B, H, L_Q, sample_k) 的注意力分数矩阵。
        Q.unsqueeze(-2) 表示在倒数第二个维度上增加一个新的维度；K_sample.transpose(-2, -1) 表示将倒数第二个维度和倒数第一个维度进行转置。
        .squeeze(-2) 是对计算结果进行压缩操作，将结果张量中的尺寸为 1 的维度进行去除，以得到最终的输出。
        '''
        Q_K_sample = torch.matmul(Q.unsqueeze(-2), K_sample.transpose(-2, -1)).squeeze(-2)

        # find the Top_k query with sparisty measurement
        '''
        整个代码的作用是计算矩阵 Q_K_sample 在某个维度上的最大值与平均值之差，并将结果存储在变量 M 中。   
        
        具体来说，在给定的代码中，Q_K_sample.max(-1)[0] 表示对矩阵 Q_K_sample 在倒数第一个维度上进行最大值的计算，返回的是最大值数组。
        而 torch.div(Q_K_sample.sum(-1), L_K) 则表示计算矩阵 Q_K_sample 在倒数第一个维度上的求和，并除以 L_K，即该维度的长度。     
        最后，通过减法运算符 - 将这两个结果进行相减，并赋值给变量 M。
        
        torch.div 函数将 input 张量中的每个元素分别与 scalar 或 other 张量中对应位置的元素进行除法运算。输出是一个新的张量，其中每个元素都是相应位置的除法结果。
        
        这行代码计算每个查询的稀疏性度量 M。它首先找到每个查询的最大注意力分数和总注意力分数，然后计算它们的差值。这个差值表示了查询的稀疏性，分数较大的查询更稀疏。
        '''
        M = Q_K_sample.max(-1)[0] - torch.div(Q_K_sample.sum(-1), L_K)

        '''
        对张量 M 进行从大到小的排序，并返回前 n_top 个最大值的索引。
        M 是一个张量。通过调用 .topk(n_top, sorted=False) 方法，我们可以获取到 M 张量中前 n_top 个最大值及其对应的索引。
        sorted=False 则表示结果不需要按大小进行排序。
        
        [1] 表示索引部分，即选取的查询索引。
        '''
        M_top = M.topk(n_top, sorted=False)[1]

        # use the reduced Q to calculate Q_K
        '''
        从原始查询向量 Q 中选择相应的查询向量。它的结果是一个形状为 (B, H, n_top, E) 的张量，表示选择的查询。
        根据 M_top 中的索引，从张量 Q 中选择特定位置的子张量。
        
        torch.arange(B) 是一个 PyTorch 中的函数，用于生成从 0 到 B-1 的整数序列。它返回一个张量，其中的元素按照递增顺序排列。
        具体来说，torch.arange(B) 将生成一个形状为 (B,) 的一维张量，其中包含了从 0 到 B-1 的整数值。    
        如果 B 的值为 5，那么 torch.arange(B) 的输出结果为：tensor([0, 1, 2, 3, 4])
        
        在这里，使用的是多维索引的方式。
        通过 torch.arange(B)[:, None, None]，我们创建了一个形状为 (B, 1, 1) 的张量，其中每个元素都是从 0 到 B-1 的整数。
        torch.arange(H)[None, :, None] 创建了一个形状为 (1, H, 1) 的张量，其中每个元素都是从 0 到 H-1 的整数。
        然后，通过 M_top 中的索引，在第三个维度上选择相应的子张量。
        最后，使用 : 表示选择所有的列。
        '''
        Q_reduce = Q[torch.arange(B)[:, None, None],
                     torch.arange(H)[None, :, None],
                     M_top, :] # factor*ln(L_q)

        #计算最终的查询-键注意力分数 Q_K，它是选取的查询与键向量的点积注意力分数矩阵
        Q_K = torch.matmul(Q_reduce, K.transpose(-2, -1)) # factor*ln(L_q)*L_k

        return Q_K, M_top

    #用于初始化上下文矩阵
    def _get_initial_context(self, V, L_Q): #L_Q（查询的长度）。
        '''
        获取值向量 V 的形状信息，其中：
        B 表示批量大小（batch size）。
        H 表示头数（注意力头数），通常用于多头注意力机制。
        L_V 表示值的序列长度，也就是值向量中的序列元素数量。
        D 表示每个值向量的维度。
        '''
        B, H, L_V, D = V.shape

        # 如果不使用掩码，直接取值向量的均值作为初始化上下文；如果使用掩码，进行累积求和。
        if not self.mask_flag:
            # V_sum = V.sum(dim=-2)
            '''
            如果不使用掩码，这行代码计算值向量 V 沿着倒数第二维度（序列维度）的平均值 V_sum。
            这是因为在自注意力机制中，通常将所有值向量的平均值作为初始上下文。
            '''
            V_sum = V.mean(dim=-2)

            '''
            通过将平均值 V_sum 扩展为上下文 context，以适应查询的序列长度 L_Q。具体操作包括：

            使用 unsqueeze 方法在倒数第二维度上扩展，以将 V_sum 的形状从 (B, H, D) 扩展为 (B, H, 1, D)。
            unsqueeze() 方法用于在指定维度上增加一个维度。参数 -2 表示在倒数第二个维度上增加一个维度。
            具体来说，它将 V_sum 张量的形状从 (B, H, V_sum.shape[-1]) 扩展为 (B, H, 1, V_sum.shape[-1])。
            通过增加一个维度，可以使得 V_sum 的形状与 contex 的形状一致，以便进行后续的扩展操作。
            
            使用 expand 方法将 V_sum 扩展为形状 (B, H, L_Q, D)，以匹配查询的序列长度。
            expand() 方法用于将张量沿着指定的维度进行扩展。
            参数 B, H, L_Q, V_sum.shape[-1] 指定了每个维度的扩展倍数，其中 B、H、L_Q 是预设的值，
            而 V_sum.shape[-1] 则表示保持原始张量在最后一个维度上的大小不变。
            具体来说，它将 contex 张量的形状从 (B, H, 1, V_sum.shape[-1]) 扩展为 (B, H, L_Q, V_sum.shape[-1])，
            
            使用 clone 方法创建上下文的副本，确保不会在后续的操作中改变原始值。
            
            综上所述，通过使用 unsqueeze() 和 expand() 方法，可以将 V_sum 张量扩展为与 contex 张量形状一致的多维张量
            
            综合起来，这行代码的作用是创建一个具有形状 (B, H, L_Q, D) 的新张量，
            它是通过在原始平均值张量 V_sum 的倒数第二个维度上插入一个新维度，并将维度扩展以匹配指定形状的。
            这个新张量将用作上下文矩阵的初始值，并在后续的注意力计算中逐步更新。
            '''
            contex = V_sum.unsqueeze(-2).expand(B, H, L_Q, V_sum.shape[-1]).clone()

        else: # use mask
            #查询的序列长度 L_Q 必须等于值的序列长度 L_V。这是因为掩码通常用于自注意力机制，其中查询和值的序列长度应该相同。
            assert(L_Q == L_V) # requires that L_Q == L_V, i.e. for self-attention only

            '''
            V.cumsum(dim=-2)表示对张量 V 沿着倒数第二个维度进行累加求和操作。
   
            例如，如果 V 是一个二维张量，形状为 (m, n)，那么 V.cumsum(dim=-2) 将返回一个相同形状的张量，
            其中每个元素都是原始张量中对应位置及其之前所有元素的累加和。
            
            V = torch.tensor([[1, 2, 3],
                              [4, 5, 6]])
            
            result = V.cumsum(dim=-2)
            print(result)
            输出结果为：
            
            tensor([[1, 2, 3],
                    [5, 7, 9]])
            注意，dim=-2 表示倒数第二个维度，也可以理解为行维度（如果张量是二维的话）。在其他维度上的元素保持不变，只有该维度上的元素发生了累加求和的变化。
            '''
            contex = V.cumsum(dim=-2)

        return contex

    '''
    用于更新上下文矩阵
    输入参数：context_in（输入上下文）、V（值向量）、scores（注意力分数）、index（Top-k查询的索引）、L_Q（查询的长度）、attn_mask（注意力掩码）。
    根据注意力掩码，对注意力分数进行处理，然后计算加权和得到新的上下文。
    B=32,H=8,D=64
    L_V,L_Q:96
    scores,attn:tensor(32,8,25,96)
    attns:32,8,96,96
    context_in:32,8,96,64
    index:32,8,25
    v:32,8,96,64
    '''
    def _update_context(self, context_in, V, scores, index, L_Q, attn_mask):
        B, H, L_V, D = V.shape

        if self.mask_flag:

            #创建一个注意力掩码（attn_mask）。ProbMask 是一个用于生成掩码的辅助函数。
            #它根据给定的参数生成一个掩码张量，将注意力分数中的某些位置标记为不可见（masked）
            attn_mask = ProbMask(B, H, L_Q, index, scores, device=V.device)

            #将注意力分数张量 scores 中掩码 attn_mask 中标记为不可见的位置的分数替换为负无穷大（-∞）。
            #这是为了使这些位置在 softmax 操作中的权重接近于零，从而不影响注意力的计算结果。
            scores.masked_fill_(attn_mask.mask, -np.inf)

        #计算注意力权重 attn，它是通过对注意力分数 scores 执行 softmax 操作得到的。softmax 操作将分数归一化为概率分布，用于权重值。
        attn = torch.softmax(scores, dim=-1) # nn.Softmax(dim=-1)(scores)

        '''
        1、用计算得到的注意力权重 attn 对值向量 V 进行加权求和，然后将结果更新到上下文矩阵 context_in 中。这一步实现了注意力机制的权重汇聚操作。
        这是注意力机制中的核心操作，它实现了对不同查询的值的加权汇总，从而生成了新的上下文信息，用于后续的处理。
              
        2、        
        torch.arange(B)[:, None, None]：这部分代码创建了一个形状为 (B, 1, 1) 的张量，其中 B 表示批量大小。它的作用是生成一个范围从 0 到 B-1 的序列，然后通过 None 进行维度扩展，以便与后续操作相匹配。
        
        torch.arange(H)[None, :, None]：这部分代码创建了一个形状为 (1, H, 1) 的张量，其中 H 表示注意力头数。它的作用类似于前面的操作，生成一个范围从 0 到 H-1 的序列，并通过 None 进行维度扩展。
        
        index：这是之前计算得到的Top-k查询的索引，形状为 (B, H, n_top)，其中 n_top 表示选择的Top-k数量。
        index 是一个张量，用于指定在第三个维度上进行索引。
        
        : 表示对最后一个维度（索引为 -1）上的所有元素进行索引。
        
        context_in[torch.arange(B)[:, None, None], torch.arange(H)[None, :, None], index, :] 是使用了 PyTorch 的索引操作，对 context_in 张量进行了切片操作。
        是通过索引的方式从 context_in 中获取特定位置的元素。
        
        通过以上索引操作，可以获取到 context_in 张量中指定位置的元素。
        结果将是一个形状为 (B, H, L_Q, D) 的张量，其中 B 表示批次大小，H 表示头数，L_Q 表示查询序列长度，D 表示特征维度。        
        
        3、
        torch.matmul(attn, V).type_as(context_in)：
        将注意力权重 attn 与值向量 V 进行矩阵乘法运算，得到的结果是一个形状为 (B, H, n_top, D) 的张量，其中 D 表示每个值向量的维度。
        
        使用 type_as(context_in) 保持结果与 context_in 张量的数据类型一致。
        
        4、
        context_in[...]：最后，通过使用上面生成的索引和矩阵乘法的结果，将加权的值汇总到上下文矩阵 context_in 的特定位置。
     
        context_in[torch.arange(B)[:, None, None], torch.arange(H)[None, :, None], index, :]：
        这部分代码使用广播机制，将生成的索引应用于上下文矩阵 context_in 中。
        它的效果是根据索引位置选择特定的元素位置，以更新上下文矩阵的值。

        这里涉及的是 context_in 张量和 torch.matmul(attn, V) 张量之间的操作。
        要使这两个张量具有相同的形状以进行元素级别的赋值，PyTorch 使用了广播机制，这是一种非常方便和高效的方式。
        
        广播机制的工作原理如下：        
        PyTorch会自动确定两个张量的最小形状，然后将它们扩展到具有相同形状的维度。        
        扩展的过程不会实际复制数据，只是指示了如何对齐张量的形状。
        
        在上面的代码中，torch.arange(B)[:, None, None] 和 torch.arange(H)[None, :, None] 
        分别生成形状为 (B, 1, 1) 和 (1, H, 1) 的张量，
        但它们需要与 torch.matmul(attn, V) 的结果进行匹配，这个结果的形状是 (B, H, n_top, D)。
        
        广播机制会自动将这两个张量扩展为相同的形状，以匹配 torch.matmul(attn, V) 的形状 (B, H, n_top, D)。
        这意味着 torch.arange(B)[:, None, None] 和 torch.arange(H)[None, :, None] 
        将在相应的维度上扩展为 (B, H, n_top, 1)，以便与 torch.matmul(attn, V) 进行元素级别的操作。
        这就是广播机制的威力：使不同形状的张量能够进行元素级别的运算，而无需手动扩展或复制数据。
        '''

        context_in[torch.arange(B)[:, None, None],
                   torch.arange(H)[None, :, None],
                   index, :] = torch.matmul(attn, V).type_as(context_in)

        #检查是否需要输出注意力分数
        #attns用于存储多头注意力机制的注意力权重矩阵，而attn则用于表示单个头部的注意力权重向量。 ??
        if self.output_attention:
            '''
            这行代码创建一个全1的张量 attns，用于存储注意力矩阵。
            该矩阵的形状是 (B, H, L_V, L_V)，其中 L_V 表示值的序列长度。
            这个矩阵初始化为均匀分布的注意力

            确保新创建的张量 attns 具有与另一个张量 attn 相同的数据类型（dtype）
            '''
            attns = (torch.ones([B, H, L_V, L_V])/L_V).type_as(attn).to(attn.device)

            '''
            这段代码的目的是将注意力权重矩阵 attn 更新到 attns 矩阵的特定位置，以存储和跟踪注意力机制的结果。
            这个操作通常用于可视化注意力分布或进行后续分析，以理解模型的关注点。
            
            attns 是一个形状为 (B, H, L_V, L_V) 的张量，它用于存储注意力矩阵。
            这个矩阵是用全1的初始值填充的，形状与值序列的长度相关（L_V）。
            
            torch.arange(B)[:, None, None] 和 torch.arange(H)[None, :, None] 是用来生成索引的操作，
            它们分别生成形状为 (B, 1, 1) 和 (1, H, 1) 的张量。这些张量的目的是为了在后续操作中确定要更新的位置。
            
            index 是之前计算得到的 Top-k 查询的索引，形状为 (B, H, n_top)，其中 n_top 表示选择的 Top-k 数量。
            
            = attn：这是赋值操作，它将计算得到的注意力权重矩阵 attn 的值赋给 attns 矩阵中的特定位置。具体操作包括：
            
            attns[...]：通过使用前面生成的索引，确定要更新的位置。这个操作通过广播机制确保 attn 的值正确地分配到了 attns 的特定位置。
            '''
            attns[torch.arange(B)[:, None, None], torch.arange(H)[None, :, None], index, :] = attn

            return (context_in, attns)
        else:
            return (context_in, None)

    def forward(self, queries, keys, values, attn_mask):
        '''
        queries：(B, L_Q, H, D)
        keys：(B, L_K, H, D)，
        values,(B, L_V, H, D)，
        attn_mask：注意力掩码张量，形状为 (B, H, L_Q, L_K)，
        '''

        #在给定的上下文中，"_"(下划线)被用作占位符来表示某个维度或值的大小，而不指定具体数值。
        # 这种情况下，可以理解为具体数值未知或者暂时无关紧要，只需要知道该维度存在即可。
        # 因此，在键矩阵的形状中，"_" 表示一个未指定的维度大小。
        B, L_Q, H, D = queries.shape
        _, L_K, _, _ = keys.shape

        #这一部分代码对输入张量进行一些形状变换操作，目的是为了将注意力头数 H 移动到适当的位置以进行矩阵操作。
        # 通常，注意力计算需要将注意力头数放在中间的维度，这样可以更方便地进行矩阵乘法和注意力计算。
        queries = queries.transpose(2,1)
        keys = keys.transpose(2,1)
        values = values.transpose(2,1)

        '''
        这部分代码计算了用于注意力机制的两个参数 U_part 和 u，这些参数用于控制注意力计算的复杂度，以便加速计算并减少计算资源的使用。
        U_part 的计算：
        
        self.factor 是一个超参数，用于调整 U_part 的大小。
        np.ceil(np.log(L_K)) 计算了输入序列键（Key）的长度 L_K 的自然对数，并向上取整。
        这是为了获得一个与序列长度相关的值，以用于控制注意力的计算复杂度。
        
        .astype('int').item() 将上述结果转换为整数类型，以确保它是一个整数值。
        U_part 最初被计算为 self.factor 乘以 np.ceil(np.log(L_K)) 的结果。
               
        类似地，u 的计算方式与 U_part 相似，但是它是根据查询序列的长度 L_Q 计算的。
        
        接下来的两行代码是为了确保 U_part 和 u 不超过键和查询序列的实际长度。如果计算得到的值超过了序列的长度，那么将使用序列的长度来代替，以确保不会超出序列的范围。这是因为注意力计算不应该超过序列的实际长度，否则会导致错误。
        
        总之，U_part 和 u 是根据输入序列的长度 L_K 和 L_Q 计算得到的参数，它们用于控制注意力计算的复杂度，并确保不会超过序列的实际长度。这有助于提高模型的计算效率。
        '''

        U_part = self.factor * np.ceil(np.log(L_K)).astype('int').item() # c*ln(L_k)
        u = self.factor * np.ceil(np.log(L_Q)).astype('int').item() # c*ln(L_q) 

        U_part = U_part if U_part<L_K else L_K
        u = u if u<L_Q else L_Q

        #计算采样后的查询-键（Q-K）注意力分数，以及选择相应的索引
        #U_part 和 u 是根据输入序列长度计算得到的参数，用于控制注意力计算的复杂度。
        scores_top, index = self._prob_QK(queries, keys, sample_k=U_part, n_top=u) 

        # add scale factor
        #将注意力分数乘以一个缩放因子 scale，通常是查询向量的维度 D 的倒数的平方根。
        scale = self.scale or 1./sqrt(D)
        if scale is not None:
            scores_top = scores_top * scale

        '''
        初始化上下文矩阵 context，
        然后根据注意力分数将上下文矩阵进行更新。
        更新后的上下文矩阵 context 包含了加权的值向量，用于捕捉关于输入序列的上下文信息。
        最后，函数返回上下文矩阵并可选地返回注意力分数 attn。
        '''
        # get the context
        context = self._get_initial_context(values, L_Q)
        # update the context with selected top_k queries
        context, attn = self._update_context(context, values, scores_top, index, L_Q, attn_mask)
        
        return context.transpose(2,1).contiguous(), attn


class AttentionLayer(nn.Module):
    def __init__(self, attention, d_model, n_heads, 
                 d_keys=None, d_values=None, mix=False):
        super(AttentionLayer, self).__init__()

        d_keys = d_keys or (d_model//n_heads)
        d_values = d_values or (d_model//n_heads)

        self.inner_attention = attention
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)
        self.n_heads = n_heads
        self.mix = mix

    def forward(self, queries, keys, values, attn_mask):
        B, L, _ = queries.shape
        _, S, _ = keys.shape
        H = self.n_heads

        '''
        1、首先，通过 self.query_projection(queries) 将 queries 张量作为输入传递给模型中的 query_projection 层。
        该层将对输入进行线性变换，将其投影到一个新的空间中。这个投影操作可以用于改变特征维度或进行特征转换。
        
        2、接着使用 .view(B, L, H, -1) 对投影后的张量进行形状调整。具体而言:
        通过这个形状调整操作，将投影后的张量重新组织为形状为 (B, L, H, -1) 的四维张量，
        其中 B 表示批次大小，L 表示序列长度，H 表示头数，-1 表示其他维度根据输入张量的大小自动计算。
        
        这段代码的目的是对 queries 张量进行投影操作，并按照一定规则重新调整其形状，以便后续的计算和处理。
        
        3、，self.query_projection 是一个线性层 (Linear Layer)，但在函数定义中没有显示传入 queries 参数。
        这是因为 PyTorch 中的线性层 (nn.Linear) 不需要在初始化时显式传入输入张量，而是在前向传播时将输入张量作为参数传递给该层。

        在你的例子中，self.query_projection 的初始化语句 nn.Linear(d_model, d_keys * n_heads)，
        指定了输入维度 d_model 和输出维度 d_keys * n_heads，但它并不需要显式传入 queries。
        当你在前向传播函数中调用 self.query_projection(queries) 时，
        PyTorch 会自动将 queries 作为输入张量传递给线性层，进行线性变换，并返回结果。
        
        因此，queries 是在前向传播时传递给 self.query_projection 的，而不是在初始化中传递的。这是 PyTorch 中的常见做法，
        允许模型的权重自动适应输入的形状。
        
        4、在Transformer模型中，对queries进行线性变换的原因是为了将其从输入数据的特征空间映射到另一个特征空间，以便进行后续的注意力计算。

        具体来说，在Transformer模型中，queries、keys和values，都是通过线性变换从输入数据中得到的。
        
        对queries进行线性变换的目的是为了将其从输入数据的特征空间映射到另一个特征空间，以便进行后续的注意力计算。
        这个线性变换是通过一个权重矩阵和一个偏置向量来实现的，这两个参数在创建self.query_projection时被初始化，并在训练过程中被更新。
        
        在进行线性变换后，queries将被映射到一个新的特征空间，这个特征空间与keys和values的特征空间相同。
        这样，我们就可以通过计算queries和keys之间的相似度，来得到每个位置上的注意力权重。
        然后，我们可以使用这些注意力权重来对values进行加权求和，以得到最终的输出。

        5、映射到一个新的特征空间：
        
        假设我们有一个输入数据，其形状为(batch_size, sequence_length, d_model)，其中d_model是输入数据的特征维度。
        在Transformer模型中，我们通常会使用三个线性层来将输入数据映射到三个不同的特征空间，分别得到queries、keys和values。

        假设self.query_projection的权重矩阵的形状为(d_model, d_keys * n_heads)，偏置向量的形状为(d_keys * n_heads,)。
        那么，当我们将输入数据传入self.query_projection时，将会进行如下的线性变换：
        
        queries = input_data @ weight_matrix + bias_vector
        其中@表示矩阵乘法。这个线性变换将输入数据从d_model维映射到d_keys * n_heads维，得到一个新的特征向量queries。
        这个新的特征向量在不同的位置上具有不同的权重，可以用来查询不同的信息。
        
        类似的，我们也可以使用另外两个线性层来将输入数据映射到另外两个特征空间，分别得到keys和values。
        这样，我们就可以通过计算queries和keys之间的相似度，来得到每个位置上的注意力权重。
        然后，我们可以使用这些注意力权重来对values进行加权求和，以得到最终的输出。
        '''

        #Q,K,V，都从(32,96,512)映射到(32,96,8,64),拆分成多头的样式
        queries = self.query_projection(queries).view(B, L, H, -1)
        keys = self.key_projection(keys).view(B, S, H, -1)
        values = self.value_projection(values).view(B, S, H, -1)

        #调用attn.probAttention.forward()
        #out形状(32,96,8,64)
        out, attn = self.inner_attention(
            queries,
            keys,
            values,
            attn_mask
        )
        if self.mix:
            out = out.transpose(2,1).contiguous()

        '''
        通过这个形状调整操作，将张量 out 重新组织为形状为 (B, L, -1) 的三维张量，
        其中 B 表示批次大小，L 表示序列长度，-1 表示根据其他维度自动计算。
        这种形状调整常用于将多头注意力计算后的张量重新调整为原始序列的形状，以便进行后续处理或输出。
        '''
        out = out.view(B, L, -1)

        '''
        在这个过程中，self.out_projection的作用是将经过注意力计算后的输出数据out投影到一个与输入数据的特征空间相同的特征空间。
        这样，我们就可以将out与输入数据进行相加或其他操作，以得到最终的输出。

        因此，即使d_values * n_heads等于d_model，我们仍然需要进行self.out_projection的处理。
        这是因为我们需要将out投影到一个与输入数据的特征空间相同的特征空间，以便进行后续的计算。
        这是Transformer模型中的一个重要步骤，对于模型的性能有着至关重要的影响。
        '''
        out = self.out_projection(out)
        return out, attn

        #return self.out_projection(out), attn
