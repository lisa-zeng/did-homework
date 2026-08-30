# 稳健性检验前置：复现主回归结果

## 检验目的

在开始任何稳健性检验之前，先确认基线系数与已有输出一致。这是"先验证、再扩展"的工作流习惯——如果连主回归都无法复现，后续所有检验都没有意义。

## Prompt（四要素）

```
【目标】
使用 data/raw/digital_transformation_firm_panel.csv 复现 DID 主回归结果。

具体操作：
1. 读取数据文件，确认变量存在：log_tfp, digital, capital_intensity, export_share,
   soe, firm_id, year；
2. 运行 TWFE 回归：
   log_tfp ~ digital + capital_intensity + export_share + soe
            + C(firm_id) + C(year)
   标准误聚类到 firm_id；
3. 记录 digital 的系数、聚类标准误、t 值、p 值、样本量；
4. 将结果与 output/python_did_results.csv 中的基线数值对比（误差应 < 0.001）；
5. 将回归结果保存为 output/python_did_results_replicated.csv。

【边界】
- 这是合成数据演示，结果不能解释为真实因果证据；
- 不要虚构任何文献；
- 只读 data/，不修改原始数据；
- 必须使用聚类标准误（cov_type="cluster"），不得使用稳健标准误或无聚类。

【验证】
- digital 系数应与 output/python_did_results.csv 中的基线一致（误差 < 0.001）；
- 标准误应与基线一致（误差 < 0.001）；
- 样本量应为 3,240（360 家企业 × 9 年）；
- 若不一致，需报告差异并分析原因（如数据版本不同、聚类方式不同等）。

【汇报】
请汇报：
- digital 系数、聚类标准误、t 值、p 值；
- 样本量；
- 控制变量的系数摘要（方向、是否显著）；
- 你的观察：结果是否与基线一致？如果一致，说明数据版本正确。
```

## 结果摘要

- digital 系数：τ = 0.121（SE = 0.005，t = 25.6，p < 0.001）
- 样本量：N = 3,240
- 与 output/python_did_results.csv 基线完全一致（误差 = 0）

## 我的观察

- **符合预期**：主回归成功复现，基线系数 τ = 0.121 与已有输出完全一致。
- 这确认了数据版本正确，可以在此基础上进行后续的稳健性检验。
