# 二维 Poisson 训练

## 1. 默认目标

网格上每个单元的所有网络层都参与训练。对形状为 `[测试函数, 单元]` 的弱残差，默认 `sum` 在每个单元内对测试矩平方求和，然后对单元取平均。这样升阶后已有测试矩的系数保持不变。外边界项、内边跳跃项和守恒诊断的定义保持不变。

```python
equation_loss = weak_residual.square().sum(dim=0).mean()
```

此默认值适用于 `poisson2d`、`poisson2d_lshape`、`poisson2d_star` 和 `poisson2d_star_constant`。Heat2D 仍默认 `mean`。一维设置不变。旧二维 Poisson 实验若通过将方程权重设成测试函数个数来模拟求和，改用新默认后把该权重恢复为 1，避免重复放大。

## 2. 运行和复现

在仓库根目录使用 Python 3.10 以上、PyTorch 和 NumPy。五角星网格和完整接口测试另需 triangle。下例使用一张 CUDA 卡，CPU 运行可改为 `--device cpu` 并去掉 `--cuda-graph`。

```bash
python -m src.run --equation poisson2d --device cuda:0 --cuda-graph \
  --subdivisions-x 8 --test-degree 5 --seed 1234 \
  --adam-steps 10000 --adam-lr 0.001 --lbfgs-steps 1000 \
  --optimizer-order adam-lbfgs --run-name poisson_p5_sum

python -m unittest test_poisson2d_reduction test_training_interface
```

加 `--loss-reduction mean` 并换一个 `--run-name` 可复现历史的全矩均值。新运行的 metadata.json 和检查点都记录归约方式。继续训练旧检查点时显式传入 `--loss-reduction mean` 可保持原目标。切换归约会发出提示并重置最佳分数。损失值的尺度已经变化，请重新检查基于损失的停止阈值。

## 3. 方形验证

在 RTX 4090 上用以上训练配置，种子 1234、2024、3407，使用独立 12 阶体积分评估单位方形 128 个三角形上的正弦制造解。下表是最终相对 L² 误差，L-BFGS 线搜索实际调用闭包 1000 至 1001 次。

| 测试次数与归约 | 1234 | 2024 | 3407 | 中位数 |
|---|---:|---:|---:|---:|
| 五次 mean | 4.515% | 6.496% | 6.431% | 6.431% |
| 二次 sum | 0.507% | 0.850% | 0.559% | 0.559% |
| 五次 sum | 0.405% | 0.768% | 0.435% | 0.435% |

这些数据仅覆盖一个光滑方形算例。升阶增加了弱测试矩的数量，网络参数量保持不变。没有据此推断其他问题的升阶收敛率。
