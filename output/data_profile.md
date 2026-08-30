# Data Profile（数据自描述）

> 由 Skill 步骤 1（数据自描述）自动生成

## 识别结果

| 要素 | 值 | 说明 |
|:---|:---|:---|
| 结果变量 y | `log_tfp` | 企业全要素生产率（对数） |
| 处理变量 D | `digital` | 二元变量：处理组且在 2020 年及之后 = 1 |
| 个体标识 id | `firm_id` | 360 家企业 |
| 时间变量 t | `year` | 2016–2024（9 年面板） |
| 聚类层级 | `firm_id` | 聚类到企业层面（360 个聚类单元） |
| 控制变量集 | `capital_intensity`, `export_share`, `soe` | 资本密集度、出口占比、所有制 |

## 数据基本信息

- 文件：`data/raw/digital_transformation_firm_panel.csv`
- 行数：3240（360 家企业 × 9 年）
- 行业：chemicals, electronics, machinery, textile
- 地区：central, coastal, western
- 处理组企业数：151（占比 41.9%）
- 处理时间：所有处理组统一于 2020 年开始（single-cohort DID）

## 关键变量描述

| 变量 | 类型 | 范围 | 说明 |
|:---|:---|:---|:---|
| `log_tfp` | 连续 | [0.82, 2.86] | 全要素生产率对数 |
| `digital` | 二元 | 0/1 | 数字化处理变量 |
| `treated` | 二元 | 0/1 | 处理组标识 |
| `managerial_capability` | 连续 | [-2.86, 2.44] | 管理能力（时间不变） |
| `capital_intensity` | 连续 | [0.16, 0.90] | 资本密集度 |
| `export_share` | 连续 | [0.01, 0.77] | 出口占比 |
| `soe` | 二元 | 0/1 | 国有企业标识 |
| `labor_productivity` | 连续 | [2.26, 17.08] | 劳动生产率（备选结果变量） |

## DGP 备注

本数据由 `scripts/generate_synthetic_did.py` 合成生成，仅用于教学演示。
