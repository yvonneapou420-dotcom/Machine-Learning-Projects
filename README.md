# 🏠 House Price Prediction & FastAPI Deployment

基于 **Ames Housing（房屋价格预测）** 数据集的端到端机器学习回归与线上服务落地项目。项目将探索性数据分析（EDA）、统一特征工程与预处理流水线、多模型对比、5 折交叉验证、随机超参数搜索、残差与误差诊断、SHAP 可解释性分析、模型融合，以及 **单文件自包含 FastAPI 推理服务生成与自动化验收测试** 全部集成在单个 Notebook 中，开箱即可部署调用。

---

## ✨ 项目亮点

- **单 Notebook 工程闭环**：全部建模、分析、模型打包与 API 代码生成均在 [`1 return.ipynb`](1%20return.ipynb) 中完成，无需拆分零散脚本文件。
- **训练与推理完全一致**：采用无状态行级特征工程 `clean_and_engineer`（7 个领域衍生特征 + 17 个结构性缺失值处理）配合纯标准 `sklearn` + `LightGBM` 预处理流水线（`ColumnTransformer.set_output(transform="pandas")`），彻底避免线上线下特征口径偏差与跨模块 `pickle` 反序列化问题。
- **双树模型融合**：结合调优后的 **GradientBoostingRegressor** 与 **LGBMRegressor** 在 `log1p` 空间等权（`0.5 : 0.5`）融合，在独立测试集上取得 **RMSE = $27,261.02**、**MAE = $15,394.93**、**R² = 0.9031**，优于任一单模型。
- **生产级 FastAPI 服务**：生成的 [`app.py`](app.py) 内置参数类型与物理范围校验、域一致智能默认值补全（支持完整 79 维特征或仅传核心子集字段）、单条/批量预测接口、健康探活、模型元数据查询与 Swagger 在线文档。

---

## 📁 目录结构

```text
house_price_deployment/
├── 1 return.ipynb                 # 完整建模、分析、导出与 API 自动化验收 Notebook
├── app.py                         # 由 Notebook 生成的自包含 FastAPI 推理服务
├── requirements.txt               # API 运行核心依赖清单
├── models/
│   └── house_price_blend.pkl      # 序列化模型包（双模型管线 + 特征默认基线 + 元数据）
└── README.md                      # 项目说明文档
```

> **提示**：直接启动 API 服务仅依赖 `app.py`、`models/house_price_blend.pkl` 与 `requirements.txt`，**无需原始 CSV 数据集或运行 Notebook**。上传 GitHub 时建议忽略 `__pycache__/` 与 `.ipynb_checkpoints/`。

---

## 📊 模型效果与评估指标

数据集共 `1,460` 条样本、`79` 个原始特征（去除 `Id` 与目标变量 `SalePrice`），按 `60% / 20% / 20%` 划分为训练集（`876`）、验证集（`292`）与独立测试集（`292`），调参完成后合并训练集与验证集（`1,168` 条）重新训练并在独立测试集上评估：

### 1. 独立测试集最终对比（292 套房屋）

| 模型 | RMSE (USD) | MAE (USD) | R² |
| :--- | :---: | :---: | :---: |
| `GradientBoosting_Final` | 27,540.90 | 16,316.28 | 0.9011 |
| `LightGBM_Final` | 28,779.48 | 15,695.12 | 0.8920 |
| **`GB_LGB_Blend_Final (0.5 : 0.5)`** | **27,261.02** | **15,394.93** | **0.9031** |

### 2. 验证集模型对比参考（292 套房屋）

- **调参前对比**：`Lasso (alpha=0.0005)` RMSE `22,891.96` / R² `0.9125`，`ElasticNet` RMSE `23,796.32` / R² `0.9054`，`GradientBoosting` RMSE `26,180.70`，`Ridge (alpha=10.0)` RMSE `26,409.22`，`LightGBM` RMSE `27,374.80`，`XGBoost` RMSE `28,531.61`，`RandomForest` RMSE `28,764.80`（`Dummy` 基线 RMSE `78,710.20`）。
- **5 折交叉验证 + 随机搜索调参后（验证集）**：`LightGBM_Tuned` RMSE `26,818.07`、`GradientBoosting_Tuned` RMSE `26,948.38`，等权融合 `GB_LGB_Blend` 验证集 RMSE 降至 **`25,694.53`**（MAE `15,425.49`，R² `0.8898`）。

---

## 🛠️ 特征工程与预处理说明

1. **目标变换**：对 `SalePrice` 进行 `np.log1p` 变换（偏度由原始右偏降至 `0.12`），预测时再通过 `np.expm1` 还原为美元价格。
2. **结构性缺失处理**：
   - `PoolQC`、`MiscFeature`、`Alley`、`Fence`、`GarageType`、`BsmtQual` 等 15 个类别特征缺失填充为 `'None'`（表示“无该设施”）；
   - `GarageYrBlt`、`MasVnrArea` 缺失填充为 `0.0`。
3. **7 个领域衍生特征**（总计 `86` 维特征，One-Hot 编码后 `303` 维）：
   - `TotalSF`：地下室 + 一层 + 二层总面积
   - `TotalBath`：地上与地下室全卫/半卫加权总数
   - `HouseAge` / `RemodAge`：房龄与翻修距今时长
   - `TotalOutdoorSF`：门廊、木露台等室外总面积
   - `HasGarage` / `HasBsmt`：是否有车库、是否有地下室标志位

---

## 🚀 快速启动 API 服务

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

> 若需要从头运行 `1 return.ipynb` 重新训练模型或生成图表/SHAP 分析，请额外安装：`matplotlib`、`seaborn`、`scipy`、`xgboost`、`shap`、`jupyter`、`requests`、`httpx`。

### 2. 启动服务

```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

或者直接运行：

```bash
python app.py
```

启动成功后，在浏览器打开交互式 API 文档即可直接在线测试：
- **Swagger UI**：`http://127.0.0.1:8000/docs`
- **ReDoc**：`http://127.0.0.1:8000/redoc`

> 可通过环境变量 `HOUSE_PRICE_MODEL_PATH` 自定义模型文件路径（默认读取 `./models/house_price_blend.pkl`）。

---

## 📡 API 接口说明与调用示例

| 方法 | 路径 | 说明 |
| :---: | :--- | :--- |
| `GET` | `/` | 服务欢迎信息、当前模型名称及接口列表 |
| `GET` | `/health` | 健康探活检查（返回模型加载状态与原始特征维度） |
| `GET` | `/model/info` | 查询测试集评估指标、融合权重、79 个特征清单、默认值及合法范围 |
| `POST` | `/predict` | 单套房屋价格预测（支持完整 79 维或仅传部分核心特征） |
| `POST` | `/predict/batch` | 批量房屋价格预测（单次最多支持 500 条） |

### Python 调用示例

```python
import requests

url = "http://127.0.0.1:8000/predict"
payload = {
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
        "YrSold": 2008,
    }
}

resp = requests.post(url, json=payload)
print(resp.json())
```

**返回示例：**

```json
{
  "predicted_price": 187668.12,
  "currency": "USD",
  "model": "GB_LGB_Blend_Final",
  "model_breakdown": {
    "gradient_boosting": 176279.7,
    "lightgbm": 199792.28
  },
  "used_default_count": 62,
  "ignored_unknown_fields": []
}
```

### 批量预测示例（`POST /predict/batch`）

```python
import requests

resp = requests.post(
    "http://127.0.0.1:8000/predict/batch",
    json={
        "houses": [
            {"GrLivArea": 1710, "OverallQual": 7, "YearBuilt": 2003, "Neighborhood": "CollgCr"},
            {"GrLivArea": 2400, "OverallQual": 8, "YearBuilt": 2010, "GarageCars": 3},
        ]
    },
)
print(resp.json())
```

---

## 🔄 重新训练模型（可选）

如果需要更换数据集或修改参数重训：
1. 将数据集文件 `Housing price prediction dataset.csv` 放到项目根目录（若原训练路径不可用，Notebook 会自动回退读取当前目录下的同名文件）；
2. 从头到尾运行 [`1 return.ipynb`](1%20return.ipynb)，将自动更新 `models/house_price_blend.pkl`、`app.py`、`requirements.txt` 并执行端到端测试（含全量 292 条测试集 API 数值对齐校验与 `uvicorn` HTTP 联调）。
