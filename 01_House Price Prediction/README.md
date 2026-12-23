# House Price Prediction & FastAPI Deployment

**技术栈**：`Python` · `Scikit-learn` · `LightGBM` · `XGBoost` · `SHAP` · `FastAPI` · `Pydantic` · `Uvicorn` · `Joblib`

基于 **Ames Housing（房屋价格预测）** 数据集的端到端机器学习回归与线上服务落地项目。项目将探索性数据分析（EDA）、无泄露特征工程与预处理流水线、多模型对比、5 折交叉验证、随机超参数搜索、残差与分价格段误差诊断、SHAP 可解释性分析、三模型融合，以及 **单文件自包含 FastAPI 推理服务生成与自动化验收测试** 全部集成在单个 Notebook 中，复现与部署一站完成。

---

## 项目亮点

- **单 Notebook 工程闭环**：全部建模分析、模型打包与线上代码生成均在 `return.ipynb` 中完成，执行后自动导出单文件服务 `app.py`、运行依赖 `requirements.txt` 与模型包 `models/house_price_blend.pkl`。
- **训练与推理严格对齐**：采用无状态、纯行级确定性清洗函数 `clean_and_engineer`（7 个领域衍生特征 + 17 个结构性缺失值处理），通过 `inspect.getsource` 自动抽取源码同步至 `app.py`，配合标准 `sklearn` `ColumnTransformer` 预处理流水线，彻底消除线上线下特征口径偏差与跨模块 `pickle` 依赖问题。
- **三树模型稳健融合**：结合调优后的 **GradientBoostingRegressor**、**LGBMRegressor** 与 **XGBRegressor** 在 `log1p` 空间以 `0.3333 : 0.3333 : 0.3334` 等权融合，在独立测试集上取得 **RMSE = \$26,967.63**、**MAE = \$15,352.14**、**R² = 0.9052**，全面优于任一单模型。
- **生产级 FastAPI 服务**：生成的 `app.py` 内置参数类型与物理范围校验、类别选项合法性校验、跨字段逻辑一致性校验（年份顺序、分层面积加和、车库/地下室信号冲突）、域一致智能默认值补全、线程安全锁与 `ThreadPoolExecutor` 三模型并发推理，提供健康检查、模型元数据查询与 Swagger 在线调试文档。

---

## 项目结构

```text
01_House Price Prediction/
├── return.ipynb                          # 完整建模、分析、服务生成与自动化验收 Notebook
├── README.md                             # 项目说明文档
├── Housing price prediction dataset.csv  # Ames Housing 原始数据集（需本地准备，见下方说明）
├── app.py                                # [运行 Notebook 自动生成] 单文件 FastAPI 推理服务
├── requirements.txt                      # [运行 Notebook 自动生成] 线上服务依赖清单
└── models/
    └── house_price_blend.pkl             # [运行 Notebook 自动生成] 融合模型包与字段校验元数据
```

---

## 快速开始与 API 部署

### 1. 准备数据集

将数据集文件 **`Housing price prediction dataset.csv`** 放置于以下任意位置即可（Notebook 会按顺序自动识别）：
- 项目根目录 `./Housing price prediction dataset.csv`
- 数据子目录 `./data/Housing price prediction dataset.csv`
- 或通过环境变量指定路径：`HOUSE_PRICE_DATA_PATH=/path/to/Housing price prediction dataset.csv`

### 2. 一键训练、导出并运行自动化验收

使用 Jupyter 打开 [`return.ipynb`](return.ipynb)，点击 **Kernel → Restart & Run All**：
1. 自动完成数据划分、多模型评估、调参、诊断与三模型重训打包；
2. 在当前目录自动生成 `app.py`、`requirements.txt` 与 `models/house_price_blend.pkl`；
3. 自动运行 `FastAPI TestClient` 全接口测试（含全量测试集批量一致性校验与 12 类异常输入 HTTP 400 拦截）以及真实 `uvicorn` 子进程端口联调。

### 3. 启动线上 API 服务

安装运行依赖并启动服务：

```bash
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
# 或直接运行：python app.py
```

启动后访问交互式 Swagger 文档：**`http://127.0.0.1:8000/docs`**

| 接口 | 说明 |
| :--- | :--- |
| `GET /` | 服务状态与可用端点概览 |
| `GET /health` | 健康探活，校验模型包是否已就绪加载 |
| `GET /model/info` | 查看模型指标、权重、核心 17 维字段、全部 79 维特征默认值与合法取值范围 |
| `POST /predict` | 单套房屋估价（支持完整 79 维特征或仅传入核心 17 维特征，缺省字段自动智能补全） |
| `POST /predict/batch` | 批量房屋估价（单次最多支持 500 条） |

### 4. 调用示例（精简核心特征）

请求 `POST /predict`：

```json
{
  "features": {
    "GrLivArea": 1710,
    "OverallQual": 7,
    "YearBuilt": 2003,
    "YearRemodAdd": 2003,
    "TotalBsmtSF": 856,
    "1stFlrSF": 856,
    "2ndFlrSF": 854,
    "FullBath": 2,
    "HalfBath": 1,
    "BedroomAbvGr": 3,
    "GarageCars": 2,
    "GarageArea": 548,
    "Neighborhood": "CollgCr",
    "KitchenQual": "Gd",
    "ExterQual": "Gd",
    "LotArea": 8450,
    "YrSold": 2008
  }
}
```

返回数据结构示例：

```json
{
  "predicted_price": "<融合模型预测房价 (USD)>",
  "currency": "USD",
  "model": "GB_LGB_XGB_Blend_Final",
  "model_breakdown": {
    "gradient_boosting": "<GradientBoosting 单模型估价>",
    "lightgbm": "<LightGBM 单模型估价>",
    "xgboost": "<XGBoost 单模型估价>"
  },
  "used_default_count": "<使用训练集基线默认值补全的字段数>",
  "ignored_unknown_fields": []
}
```

---

## 模型效果与评估指标

原始数据共 `1,460` 条样本（`81` 列，去除 `Id` 与目标变量 `SalePrice` 后为 `79` 个原始特征），按 **`60% / 20% / 20%`** 划分为训练集（`876`）、验证集（`292`）与独立测试集（`292`）。所有调参均仅在训练集 + 5 折交叉验证上完成，调优后合并训练集与验证集（`1,168` 条）重新训练并在完全未参与训练/调参的独立测试集上评估。

### 1. 独立测试集最终对比（292 套房屋）

|                  Model |       RMSE |        MAE |     R2 |
| ---------------------: | ---------: | ---------: | -----: |
| GB_LGB_XGB_Blend_Final | 26967.6324 | 15352.1395 | 0.9052 |
|          XGBoost_Final | 27089.9442 | 15878.6289 | 0.9043 |
| GradientBoosting_Final | 27540.8957 | 16316.2829 | 0.9011 |
|         LightGBM_Final | 28779.4775 | 15695.1175 | 0.8920 |

### 2. 模型筛选依据：为什么未选用单次排名第一的线性模型？

线性模型（`Lasso`、`ElasticNet`）在单次验证集上分数靠前，但在 5 折交叉验证中标准差高达 **7.7 万～8.4 万美元**，一旦遇到未见过的稀疏独热类别或大面积样本，在 `log1p` 空间做线性外推并在 `expm1` 还原后极易放大误差。因此选定表现稳健的 **GradientBoosting**、**LightGBM** 与 **XGBoost**：前两者交叉验证均值与稳定性最优；**XGBoost** 在默认参数下存在严重过拟合（交叉验证 Train RMSE 仅 `351.49`，CV RMSE 为 `31,372.98`），通过限制树深、提高叶节点最小权重与加强 L1/L2 正则化调优后，验证集单模型跃居第一，最终三模型等权融合取得最低误差。

### 3. 验证集多模型对比与 5 折交叉验证




#### 单次验证集多模型对比（292 套）

|            Model |       RMSE |        MAE |      R2 |
| ---------------: | ---------: | ---------: | ------: |
|            Lasso | 22891.9640 | 14765.6776 |  0.9125 |
|       ElasticNet | 23796.3170 | 15292.9587 |  0.9054 |
| GradientBoosting | 26180.7039 | 16665.0246 |  0.8855 |
|            Ridge | 26409.2218 | 16555.4232 |  0.8835 |
|         LightGBM | 27374.7975 | 17080.3453 |  0.8749 |
|          XGBoost | 28531.6093 | 18103.9722 |  0.8641 |
|     RandomForest | 28764.8025 | 18251.2217 |  0.8618 |

*(注：均值填充 Baseline `DummyRegressor` 的验证集 RMSE 为 `78,710.20`、`R2 = -0.0345`。)*

#### 5 折交叉验证对比（训练集 876 套）

|            Model | Train_RMSE_Mean | Train_RMSE_Std | CV_RMSE_Mean | CV_RMSE_Std |
| ---------------: | --------------: | -------------: | -----------: | ----------: |
| GradientBoosting |      11607.6367 |       329.7950 |   28704.0993 |  10809.9794 |
|         LightGBM |      10003.0050 |      1841.3999 |   28822.8366 |   9146.2693 |
|     RandomForest |      12479.4732 |      1335.4566 |   30178.8304 |   9196.2688 |
|          XGBoost |        351.4941 |        41.7765 |   31372.9801 |   9430.7318 |
|            Lasso |      18404.4234 |      1860.7338 |   61726.3301 |  78527.9096 |
|       ElasticNet |      17702.2803 |      1767.7212 |   62167.2034 |  77265.7489 |
|            Ridge |      21599.8814 |      3172.0147 |   65993.3674 |  84143.9576 |

#### 调参后验证集结果与融合权重选择（292 套）

|                                   Model |       RMSE |        MAE |     R2 |
| --------------------------------------: | ---------: | ---------: | -----: |
| GB_LGB_XGB_Blend (0.3333:0.3333:0.3334) | 25487.3976 | 15159.5925 | 0.8915 |
|                           XGBoost_Tuned | 26106.9589 | 15905.3403 | 0.8862 |
|                          LightGBM_Tuned | 26818.0671 | 16237.3993 | 0.8799 |
|                  GradientBoosting_Tuned | 26948.3759 | 16384.3124 | 0.8787 |

在验证集上进行步长 `0.1` 的 66 组权重网格搜索，最优组合（`0.4:0.2:0.4`）RMSE 为 `25,485.19`，与稳健等权基准仅差 `2.20 USD`（远低于设定的 `100 USD` 阈值），因此最终选用稳健等权融合权重 `0.3333 : 0.3333 : 0.3334`。

</details>

---

## 特征工程、误差诊断与可解释性

### 1. 特征工程与预处理

1. **目标变换**：对 `SalePrice` 进行 `np.log1p` 变换（变换后偏度降至 `0.12`，接近正态分布），推理时经数值截断保护后由 `np.expm1` 还原为美元价格，避免极端高价样本主导均方误差优化。
2. **结构性缺失处理（17 个字段）**：
   - `PoolQC`、`MiscFeature`、`Alley`、`Fence`、`GarageType`、`BsmtQual` 等 15 个类别特征缺失填充为 `'None'`（显式表达“无该设施”）；
   - `GarageYrBlt`、`MasVnrArea` 缺失填充为 `0.0`。
3. **7 个领域衍生特征**（总计 `86` 维特征：数值 `43` + 类别 `43`）：
   - `TotalSF`：地下室 + 一层 + 二层总面积
   - `TotalBath`：地上与地下室全卫/半卫加权总数
   - `HouseAge` / `RemodAge`：房龄与翻修距今时长
   - `TotalOutdoorSF`：门廊、木露台等室外总面积
   - `HasGarage` / `HasBsmt`：是否有车库、是否有地下室标志位
4. **统计类预处理严格置于 `Pipeline` 内部**：数值中位数填充 + `StandardScaler` 标准化、类别众数填充 + `OneHotEncoder(handle_unknown='ignore')` 均封装在 `sklearn` 流水线中，交叉验证每折独立拟合，防止数据泄露。

### 2. 分价格段误差诊断（验证集 292 套）

| Price_Group | Sample_Count | GB_MAE | LGB_MAE | XGB_MAE | GB_MAPE | LGB_MAPE | XGB_MAPE |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `<150k` | 122 | 11,383.38 | 11,440.28 | 11,235.29 | 10.47% | 10.55% | 10.27% |
| `150k-250k` | 124 | 13,415.77 | 14,199.32 | 13,543.70 | 6.90% | 7.29% | 6.92% |
| `250k-350k` | 36 | 31,584.94 | 30,046.31 | 30,899.19 | 10.76% | 10.51% | 10.68% |
| `350k-450k` | 8 | 41,831.77 | 29,610.26 | 31,283.26 | 10.76% | 7.55% | 8.07% |
| `>450k` | 2 | 130,089.80 | 133,170.53 | 115,799.23 | 22.17% | 22.83% | 19.83% |

- **诊断结论**：在占验证集约 **84.2%（246/292 套）** 的 `<250k` 主流成交价格区间，三模型平均相对误差率（MAPE）稳定在 **6.9%～10.6%**，中位误差仅 **\$6,404～\$11,980**。整体 RMSE 被拉升至 2.7 万美元左右，主要受极少数 `>450k` 豪宅样本（树模型叶节点均值天然低估超高价样本）以及 `SaleCondition=Family` 等非市场常态成交样本的平方放大效应影响。

### 3. SHAP 可解释性分析

基于 `shap.TreeExplainer` 对三个调优树模型及加权融合模型进行全局归因，跨模型高度一致的核心正向定价因子包括：**`TotalSF`（总面积）**、**`OverallQual`（整体建造品质）**、**`TotalBath`（总卫浴数）**、**`GrLivArea`（地上居住面积）** 与 **`OverallCond`（整体维护状况）** 等，与房产估价业务常识高度吻合。

---

## 后续工程优化方向

1. **高维稀疏特征治理与交互特征构建**：合并出现频次极低的长尾类别以降低 `OneHotEncoder` 维度爆炸，对高度右偏的 `LotArea` 等数值做对数变换、针对线性分支去除多重共线性；并在交叉验证折内严格做小区历史均价编码（Target Encoding）以及构造 `OverallQual × TotalSF` 等强交互特征，提升对高端住宅溢价的捕捉能力。
2. **异常交易样本治理与鲁棒损失**：针对 `SaleCondition=Family` 等偏离市场规律的离群交易样本及超大面积异常点，可在训练集中进一步做样本清洗、降权或引入 Huber Loss / Quantile Loss，降低少数极端点对整体拟合的牵引。
3. **跨流派 Stacking 集成**：树模型难以突破训练集房价上限的外推瓶颈；在完成特征共线性清理与平滑处理后，可将正则化线性模型与梯度提升树模型进行 Stacking 堆叠，兼顾主流价格带精度与高价区间泛化能力。
4. **扩充高价段样本**：学习曲线表明训练样本增至 700 条时三模型的验证集 RMSE 仍呈下降趋势，持续补充 30 万美元以上中高端房源样本可进一步收窄训练与验证泛化差距。
