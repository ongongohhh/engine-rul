# 基于传感器记录的发动机剩余寿命预测

工科导论课程实践 · 课题 7

用 NASA C-MAPSS FD001 的历史观测预测发动机距离失效还有多少个运行周期。两种模型使用相同的岭回归和相同的样本，分别输入 75 维统计特征和 512 维 MOMENT-1-small 特征。

## 快速运行

推荐 Python 3.12。解压后，在包含本文件的目录运行以下命令。

```bash
python -m pip install -r requirements.txt
python src/main.py
```

仓库包含 FD001 原始数据和已提取的 MOMENT 特征。依赖安装完成后，默认运行不需要联网、GPU 或模型权重。程序会重新选参、训练两个回归模型并更新 results 目录。仅查看结果可直接打开下方两张图和 [误差表](results/compare_features.csv)。

## 实验结果

| 特征 | 全部验证窗口 MAE | 测试 MAE | 测试 RMSE | 高估台数 | 低估台数 |
|---|---:|---:|---:|---:|---:|
| 统计特征 | 7.50 | 14.93 | 19.67 | 35 | 65 |
| MOMENT | 9.41 | 19.43 | 25.28 | 32 | 68 |

误差单位为运行周期。两种模型的测试 MAE 相差约 4.50 个周期。报告原记录中 MOMENT 测试 MAE 和 RMSE 为 19.42 和 25.29，本表展示仓库实测结果，差异原因尚未确定。

![四台训练发动机的传感器记录](results/sensors.png)

![八台测试发动机的真实与预测剩余寿命](results/rul.png)

预测值减真实值为正时，模型高估了可用寿命，可能导致维护偏晚。负值表示低估，可能导致维护过早。统计特征模型整体平均低估 8.86 个周期，其中真实剩余寿命超过 120 个周期的 13 台平均低估 37.78 个周期。训练标签最高取 100 个周期，模型难以区分更长的剩余寿命。详见[分段分析](results/error_by_rul_band.csv)。

## 样本与特征的对应关系

- data 中的 train_FD001.txt 和 test_FD001.txt 分别包含 100 台发动机。前两列为编号和周期，随后是 3 个工况变量和 21 路传感器。去掉读数不变的 s1、s5、s10、s16、s18、s19。RUL_FD001.txt 第 i 行给出第 i 台测试机的真实剩余周期。
- 按编号升序逐台生成窗口，每次向前移动一个周期。剩余寿命等于失效周期减窗口末端周期。仅标签使用失效时间，输入只包含截至该窗口末端的记录。测试时每台只取最后一个窗口。历史不足 60 个周期时，在开头重复第一条记录补齐。
- [训练与验证索引](results/train_index.csv)和[测试索引](results/test_index.csv)中的 row 从 0 开始，分别对应 features/moment_train.npy 和 features/moment_test.npy 的行号，也对应统计特征矩阵的行号。unit 为发动机编号，end_cycle 为最后一个可见周期。程序检查数据及特征文件的 SHA-256 和矩阵形状。
- 每路统计特征包括均值、总体标准差、最小值、最大值和线性斜率。MOMENT 输入末尾补零至 512 个时间点，前 60 位掩码为 1，输出采用均值池化。编码器按 8 个周期分块，只有前 56 个时间点形成完整分块。

## 选参与评估

按发动机划分 80 台训练、20 台验证，随机种子为 42。每台验证机随机截断 10 次，剩余周期在 7 到 145 之间，截断种子取 123。窗口不足时跳过。统计特征模型在 [270 组候选参数](results/strict_grid.csv) 中按未舍入的验证 MAE 选出窗口长度 60、标签上限 100、正则化系数 300。两种模型各自只用训练部分拟合标准化参数和回归系数，负预测值归零。

随机截断得到 175 个有效样本，按真实剩余寿命计算的 MAE 为 11.28。上表的验证 MAE 使用全部 2,672 个验证窗口及设有上限的训练标签。训练部分有 12,059 个窗口。官方测试结果按每台发动机的完整真实剩余寿命计算。探索阶段曾参考测试结果，实验仍可能存在乐观偏差。FD001 只覆盖一种工况和一种故障模式。

## 可选运行方式

仅运行统计特征可执行 `python src/main.py --stats-only`，输出至 results/statistics。

若要重新提取 MOMENT 特征，可在独立环境运行以下命令。首次运行需获取 AutonLab/MOMENT-1-small 权重，结果写入 results/recomputed。momentfm 0.1.4 声明的依赖与本次实测环境不同，先安装实测版本，再单独安装模型包。此安装流程未在全新环境验证。

```bash
python -m pip install -r requirements-model.txt
python -m pip install --no-deps momentfm==0.1.4
python src/main.py --recompute
```

## 数据和模型来源

- NASA C-MAPSS FD001。A. Saxena 等，Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation，PHM 2008。
- M. Goswami 等，MOMENT: A Family of Open Time-series Foundation Models，ICML 2024。[模型权重与说明](https://huggingface.co/AutonLab/MOMENT-1-small)。

