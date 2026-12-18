# ViewFusion 学习与复跑

这份 v1 是 Codex 协助实现并运行的参考版本。先用已有结果看懂输入和输出，再亲自做一次小实验。保留自己的修改、运行名和观察记录。报告中按真实过程说明贡献。

## 从一次权重更新看起

已经有本机特征缓存时，在 PyCharm 直接运行 [learn_step.py](learn_step.py)。这个练习在 CPU 上重复 `max3_s17` 第一批样本的更新，不改动正式训练记录。它像一个简单的训练循环，每次只处理一批数据，方便单步看清每个变量。

| 在哪里停下来 | 看什么 | 可以怎样解释 |
|---|---|---|
| `scores = model(views)` | 输入是 `[128, 3, 512]`，输出是 `[128, 10]` | 每批 128 件物体，每件从三个角度拍照。池化把三组特征合成一组，输出十个类别的分数。 |
| `loss.backward()` 之后 | `weight.grad[0, 0]` 约为 0.18075，参数本身尚未更新 | 反向传播计算损失对参数的梯度。这个正梯度表示沿增大该权重的方向走一小步，会让当前损失上升。 |
| `optimizer.step()` 之后 | 权重从约 −0.005812 变为 −0.006812 | AdamW 使用梯度的一阶、二阶矩和权重衰减更新参数。这里不能直接用学习率乘梯度来算。 |
| 再跑一次 `model(views)` | 同一批数据的损失从约 2.3113 降到 2.0933 | 这批训练样本拟合得更好了。模型能否识别新物体要在留出数据上判断。 |

手算一次池化。假设一件物体只有两张图，特征分别为 `[1, 4, 2]` 和 `[3, 2, 2]`。逐列取最大值得到 `[3, 4, 2]`，逐列取平均值得到 `[2, 3, 2]`。把每行扩展到 512 个数，原理相同。

## 先读这些函数

| 难度 | 位置 | 要弄明白的事 | 自己实践 |
|---|---|---|---|
| 入门 | [main.py](main.py) 的 `angle_indices` 和 `show_example` | 输入 120° 为什么对应编号 4？模型为什么会给出十个数？ | 换一个物体、三个角度，先猜结果再运行。 |
| 入门 | [model.py](model.py) 的 `spaced_views`、`adjacent_views` | 环上 330° 后为什么回到 0°？均匀三视角为什么只有 4 组不同组合？ | 不看代码，自己写一遍列举和去重，再跑测试。 |
| 入门 | [model.py](model.py) 的 `forward` | 三张图各有 512 个数。max 和 mean 都沿视角维度合成 512 个数。 | 手算两行三列的小例子，验证按列取最大值和平均值。 |
| 入门 | [plot.py](plot.py) 的 `plot_loss` | 日志里哪两列决定训练曲线？ | 换一个种子，标出验证集正确数最多的轮次。 |
| 基础 | [train.py](train.py) 的 `train_epoch` | 每次有 128 件物体，最后一批可以更小。为什么先清梯度，再反传，再更新？ | 打印第一批张量尺寸和训练前后同一参数的值。 |
| 基础 | [prepare.py](prepare.py) 的 `make_split` | 同一物体的不同视角为何不能分到训练和测试两边？ | 统计每类排除了多少个 ID，核对训练、验证、测试哈希不相交。 |
| 进阶 | [features.py](features.py) 的 `load_encoder`、`encode` | 冻结网络和切换到评估模式分别解决什么问题？ | 解释如果解冻最后一层，为什么不能继续只读旧特征。 |
| 进阶 | [model.py](model.py) 的 `view_weights` | 每个视角一个分数，softmax 后权重合计为 1。 | 对比同一物体不同三张图的权重，区分权重和类别概率。 |
| 进阶 | [evaluate.py](evaluate.py) 的 `choose_triple`、`paired_interval` | 验证集选角度，测试集估计效果。一次重新抽样保留某物体的全部结果。 | 解释为什么不能把 908 × 220 个预测当成相互独立的物体。 |
| 拓展 | [render.py](render.py) 的 `camera` 和 `draw_triangles` | A3 的三维坐标如何转成图片坐标？两个三角形重叠时哪一个被看见？ | 先画相机轴和一条投影线，之后再看重心坐标和深度缓冲。 |
| 拓展 | [followup.py](followup.py) 和 [demo.py](demo.py) | 四视角补充实验是看过主结果后增加的。网页读取预先算好的结果。 | 指出探索性结果与预先设计的主对照有什么区别。 |

## 亲自做一次新的实验

本机缓存已经存在。在 PyCharm 里选本项目的 `.venv/Scripts/python.exe`。在本目录打开 PowerShell，使用一个还没用过的实验名。

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py main.py --id desk_0205 --angles 0 30 60
& $py main.py --id desk_0205 --angles 0 120 240
& $py learn_step.py
& $py test_viewfusion.py
& $py train.py --quick --name my_first_run
& $py plot.py --name my_first_run --loss-only
```

短跑只用种子 17，训练单视角与三视角两个分类头，各 3 轮。原始记录在 `runs/my_first_run/history.csv`，图在 `runs/my_first_run/figures/loss.png`。这次练习没有用测试集做选模。短跑用来理解代码，正式报告中的完整实验需要按 [README](README.md) 复跑并更新相应证据。

本机已经准备好数据，若没有更改数据、渲染或特征提取，可以从下面第一行开始完整训练。先选一个未用过的目录名。执行完后逐个查看新生成的文件，检查训练曲线和两个样例。

```powershell
& $py train.py --name my_study
& $py evaluate.py --name my_study
& $py followup.py --name my_study
& $py sample.py --name my_study --save
& $py sample.py --name my_study
& $py tools/check_runs.py --name my_study --output configs/my_study.csv
& $py plot.py --name my_study
& $py main.py --name my_study --id desk_0205 --angles 0 120 240
& $py main.py --name my_study --id table_0458 --angles 0 120 240
```

建议你亲自设计一组额外验证。例如先写下“如果三张照片每张间隔 60°，准确率会在哪个范围”的预期，然后自己实现 12 个起点的循环。固定一个训练好的三视角分类器，先用验证集比较。不要根据测试结果反复改角度。保留代码差异、命令、猜测和实际数据，即使猜错也有分析价值。

## 抽查时按这个顺序讲

1. 以 `desk_0205` 为例，说明输入是同一物体的三张图，标签是 desk。分类器只拿到张量，不读取文件名或标签。
2. 从三张图得到 `[3, 512]` 特征。最大池化对 512 个位置分别取最大值，各位置可以来自不同图片。
3. 归一化后用线性层得到十个类别分数。训练时交叉熵直接读取分数。展示时才用 softmax 转成概率。
4. 指出 `loss.backward()` 计算梯度，`optimizer.step()` 更新分类头和可选注意力层。ResNet-18 的权重保持不变。
5. 打开 `runs/v1/history.csv` 里的 `max3_s17`。第 34 到 35 轮损失继续降低，验证准确率反而下降。这解释了保存第 34 轮的原因。
6. 对照 `table_0458`。相邻视角认对，均匀视角认错。全体物体上的平均收益与某一件物体上的结果可以不同。

## 写自己的贡献记录

| 你实际做的事情 | 可留的证据 |
|---|---|
| 自己设计或改写的部分 | 代码差异、为什么改、改动前后的结果 |
| 自己运行的实验 | 真实命令、运行名、时间、日志和权重 |
| 自己核对的样例 | ID、真值、预测、你观察到的视觉差异 |
| AI 和参考资料的帮助 | 实际辅助了哪些环节，自己如何发现和检查错误 |

v1 运行与个人复跑分开记录。单纯看过、改变量名或照着抄一遍，不能据此把整个模块写成独立完成。
