# 任意切分下的初始化

## 我们在哪里

这一页属于[预训练流程](README.md)的第 2 步。[预检](determinism-and-preflight.md)已经给每个随机源设好了种子，也确认了两次运行用的是同样的设置。但如果两次运行切分模型的方式不同（DP 对 FSDP，或者两种不同的 TP 规模），在第一步之前还有一样东西可能不同：初始权重。种子相同，只要初始化时 tensor 的切分方式不同，它拿到的随机数就不同。之后的每一次比较都从不同的权重出发，loss 曲线上出现差距时，就分不清是并行实现的 bug，还是初始化本来就不一样。这一页让第 0 步的权重在任何切分下都和单卡初始化的结果相同。

## 思路：随机数属于坐标，而不属于元素

PyTorch 在 CUDA 上用的生成器（Philox）没有逐个元素向前推进的状态。它是一个函数：给定种子和三个坐标，即 *subsequence*、计数器的 *block* 和 0 到 3 之间的 *lane*，就返回一个 32 位的随机数。哪个元素拿到哪组坐标，是由 kernel 的启动方式决定的。填充 kernel 启动 G 个线程，G 取决于 tensor 的大小和 GPU 的 SM 数。线程 t 使用 subsequence t，在第 k 轮把 block k 的四个 lane 依次写到元素 t + (4k + lane) · G。

下面是一个 4 × 4 的 tensor，由 G = 4 个线程从 block 0 开始填充。每一格写的是这个元素拿到的 subsequence 和 lane：

| | 第 0 列 | 第 1 列 | 第 2 列 | 第 3 列 |
|---|---|---|---|---|
| 第 0 行 | s0，lane 0 | s1，lane 0 | s2，lane 0 | s3，lane 0 |
| 第 1 行 | s0，lane 1 | s1，lane 1 | s2，lane 1 | s3，lane 1 |
| 第 2 行 | s0，lane 2 | s1，lane 2 | s2，lane 2 | s3，lane 2 |
| 第 3 行 | s0，lane 3 | s1，lane 3 | s2，lane 3 | s3，lane 3 |

现在把行切给两个 rank。rank 1 拿到第 2、3 行，也就是全局的第 8 到 15 个元素。如果它用同一个种子填充自己的分片，它的第一个元素拿到的是 subsequence 0、lane 0；而在单卡上，这个元素拿到的是 subsequence 0、lane 2。把生成器的 offset 往后挪也没有用，因为 offset 只改变 block，改变不了 subsequence 和 lane。按列切分更麻烦：两个列分片中，rank 0 持有的是全局第 0, 1, 4, 5, 8, 9, 12, 13 个元素，根本不是一段连续的区间。

**规则。** 每个 rank 只填自己的元素，但给每个元素的坐标，要和单卡给它的完全一样。rank 用元素的全局下标，加上单卡启动时的 G 和 offset，算出这组坐标。每填完一个 tensor，所有 rank 都按单卡的方式推进生成器的 offset。这和[逻辑 TP 规模](../3-kernels/collectives.md#3-fix-the-partial-sums-themselves-l5)是同一条原则，只是用在了随机数上：先固定单卡的坐标系，切分只决定哪个 rank 算哪一部分。

## 步骤

### 1. 先比较第 0 步的权重

在比较任何训练 step 之前，先用同一个种子，分别按两种切分初始化模型。然后把每个分片参数拼回完整的 tensor（DTensor 用 `full_tensor()`），和单卡初始化得到的参数逐 bit 比较。所有参数都没有任何一个 bit 不同，检查才算通过。如果没有通过，就按这一页剩下的部分来做。

### 2. 选择初始化的方式

| 做法 | 能得到什么 | 代价等级 | 什么时候选 |
|---|---|---|---|
| 由一个 rank 填出每个完整的 tensor，再把分片发给各个 rank | 和单卡一致 | 大：需要通信，而且这个 rank 要放得下每个完整的 tensor | 小模型，或者用来生成参照 |
| 每个 rank 填自己的分片，用同一个种子，或者每个分片用不同的 offset（DTensor 的 offset tracker） | 不需要通信 | 免费 | 两次运行的切分方式相同 |
| 每个 rank 用单卡坐标填自己的分片 | 在任何切分下都和单卡一致，不需要通信 | 需要一个自定义的填充 kernel，每个训练任务只跑一次 | 两次运行的切分方式不同 |

### 3. 给每个元素算出单卡坐标

对于全局展平下标为 `idx` 的元素，`G` 和 `offset` 都取单卡启动时的值：

```python
subseq = idx % G
step = idx // G
block = offset // 4 + step // 4
lane = step % 4
```

`G` 是单卡为整个 tensor 启动的线程数，即 `min(ceil(N / 256), SMs × (max threads per SM // 256)) × 256`，而不是按分片大小算出来的线程数。只要分片填不满整个 grid，后者就会更小。填充 kernel 的每个线程先根据分片在全局 tensor 里的位置，算出自己负责的元素的全局下标，再用这组坐标调用生成器，取出需要的那个 lane，最后做和 PyTorch 相同的变换。[sharded_init.py](../../examples/sharded_init/sharded_init.py) 里的 `coord_fill` 就是这样一个 kernel，支持 `uniform_` 和 `normal_`；[philox_ref.py](../../examples/sharded_init/philox_ref.py) 是这个映射在 CPU 上的模型，可以拿来和你用的 PyTorch 版本对照。这样得到的分片 tensor，在按行切分、按列切分、2 × 2 的 mesh、不均匀的展平切分以及空分片下，float32 和 bf16 都和单卡结果一致（实测，rank 在一块 GPU 上模拟，见[报告](../../examples/sharded_init/REPORT.md#cases)）。

### 4. 每个 rank 都按单卡的方式推进 offset

每填完一个 tensor，单卡会按 grid-stride 循环的轮数推进 offset，每轮加 4，共 `4 × ceil(N / 4G)`，而不是加上元素个数。每个 rank 都推进同样多，分片为空的 rank 也不例外，这样下一个 tensor 在所有 rank 上都从同一个 offset 开始。最后一个 tensor 之后的 offset 等于单卡的 offset，检查才算通过。

## 可能出错的地方

!!! warning "只挪 offset"
    让每个分片从和它位置成比例的 offset 开始，改变的只是 block，subsequence 和 lane 都没变。除了第一个 rank，其他 rank 拿到的随机数都不对。要给每个元素完整的坐标（第 3 步）。

!!! warning "offset tracker 按元素个数推进"
    每个分片用自己的 offset，结束时再按 tensor 的元素个数推进 offset，生成器就会远远越过单卡停下的位置。之后的每个 tensor 都会不同，连不切分的 tensor 也一样。要按单卡推进的量来推进（第 4 步）。

!!! warning "用了分片自己的 G"
    分片填不满 grid 时，它自己启动的 G 更小，第一轮之后的每个坐标都会错位。要用整个 tensor 在单卡上的 G。

!!! warning "超过 2 GiB 的 tensor"
    如果一个 tensor 按字节计算的范围超出了 32 位下标，PyTorch 会分几次启动来填充它。每次启动有自己的 G，并且会再取一次 offset，而在此之前已经为整个 tensor 取过一次了。不考虑这一点的分片填充，从这个 tensor 开始就会不同，后面的每个 tensor 也都会不同。要复现同样的启动方案，`sharded_init.py` 里有示例（[报告](../../examples/sharded_init/REPORT.md#cases)）。

!!! warning "`normal_` 的 lane 是成对使用的"
    正态分布用两个 32 位随机数一次生成两个值（Box-Muller 变换），所以 lane 0 和 1、lane 2 和 3 是互相依赖的。只算自己那个 lane 的随机数，得到的值就是错的。要算出整次 Philox 调用的结果再取 lane，就像生成器自带的正态函数那样。

!!! warning "换了 GPU 型号"
    G 取决于 SM 数，所以对于大于 grid 的 tensor，同一个种子在不同型号的 GPU 上，单卡结果本身就不同。分片填充如果读的是自己这块 GPU 的 SM 数，就只能和同型号的 GPU 对上。两次运行用不同的 GPU 时，要显式传入参照设备的参数。尚未验证：这一条是从 PyTorch 的启动规则和 CPU 模型推出来的，还没有在第二种 GPU 上实测。

!!! warning "这个映射是实现细节"
    PyTorch 怎样把元素映射到坐标，不属于它的 API，新版本可能会改。把模型检查（用 [philox_ref.py](../../examples/sharded_init/philox_ref.py) 对照 `uniform_`）放进回归测试，每次升级后都跑一遍。

## 小结

- 种子相同，换一种切分方式初始化，tensor 拿到的随机数就不同，因为坐标是由启动方式决定的，而不是由元素决定的。
- 比较任何训练 step 之前，先检查第 0 步的权重。
- 给每个元素单卡会给它的坐标：用它的全局下标、单卡的 G 和单卡的 offset。
- 每填完一个 tensor，所有 rank 都按单卡的方式推进 offset。
- 单卡结果本身也取决于 GPU 的 SM 数。

## 深入阅读

- [报告：每个用例、它的数字、代价和局限](../../examples/sharded_init/REPORT.md)。
- 代码：[sharded_init.py](../../examples/sharded_init/sharded_init.py)（填充 kernel 和各个用例）和 [philox_ref.py](../../examples/sharded_init/philox_ref.py)（CPU 模型）。
- [确定性与预检](determinism-and-preflight.md)负责给每个随机源设种子；这一页让同样的种子得到同样的权重。
- [集合通信](../3-kernels/collectives.md)把同一条原则用在了张量并行的部分和上。
- [Salmon et al., *Parallel Random Numbers: As Easy as 1, 2, 3* (SC 2011)](https://doi.org/10.1145/2063384.2063405) 提出了 Philox 和基于计数器的设计。
