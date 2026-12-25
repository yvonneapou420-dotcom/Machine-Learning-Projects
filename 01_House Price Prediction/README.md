# 基于机器学习的房价预测回归项目

**技术栈**：`Python` · `Scikit-learn` · `LightGBM` · `XGBoost` · `SHAP` · `FastAPI` · `Pydantic` · `Uvicorn` · `Joblib`

## 简介

基于 **Housing price prediction dataset**  数据集的端到端机器学习回归与线上服务落地项目。项目将探索性数据分析（EDA）、无泄露特征工程与预处理流水线、多模型对比、5 折交叉验证、随机超参数搜索、残差与分价格段误差诊断、SHAP 可解释性分析、三模型融合，以及 **单文件自包含 FastAPI 推理服务生成与自动化验收测试** 全部集成在单个 Notebook 中，复现与部署一站完成。

## 数据

---



- **数据来源**：Ames Housing 公开数据集（本地文件：`Housing price prediction dataset.csv`）
- **样本规模**：`1,460` 条记录、`81` 列（去除 `Id` 与目标变量 `SalePrice` 后为 **`79` 个原始特征**）
- **目标变量**：`SalePrice`（成交房价，美元）
- **数据集划分（`60% / 20% / 20%`）**：训练集 `876` 条、验证集 `292` 条、独立测试集 `292` 条；调参结束后合并训练集与验证集（`1,168` 条）重新训练，最终在完全未参与训练和调参的独立测试集上验收。

## 主要步骤

---



1. **目标变量变换**：对目标列 `SalePrice` 进行 `np.log1p` 变换（偏度降至 `0.12`，接近正态分布），减轻极端高价房对均方误差的主导影响；推理预测后再经数值截断保护由 `np.expm1` 还原为美元价格。
2. **特征工程和数据处理（`clean_and_engineer`）**：
   - **结构性缺失处理（17 个字段）**：将 `PoolQC`、`MiscFeature`、`Alley`、`GarageType`、`BsmtQual` 等 15 个类别特征的缺失填为 `'None'`（表示“无该设施”），`GarageYrBlt`、`MasVnrArea` 填为 `0.0`；
   - **构造 7 个业务衍生特征**（`TotalSF`（总面积）、`TotalBath`（加权总卫浴数）、`HouseAge`（房龄）、`RemodAge`（翻修距今年限）、`TotalOutdoorSF`（室外总面积）、`HasGarage`、`HasBsmt`）
3. **统一预处理流水线**：数据预处理和建模全部封装在 `sklearn` `Pipeline` / `ColumnTransformer` 内部（仅在训练折内拟合）：数值列使用中位数填充 + `StandardScaler` 标准化，类别列使用众数填充 + `OneHotEncoder(handle_unknown='ignore')` 独热编码。
4. **多模型筛选与调优融合**：
   - 对比 `Dummy`、`Ridge`、`Lasso`、`ElasticNet`、`RandomForest`、`GradientBoosting`、`LightGBM`、`XGBoost`；
   - **为什么淘汰单次排名靠前的线性模型？** `Lasso`/`ElasticNet` 虽在单次验证集上报错率较低，但在 5 折交叉验证中标准差高达 **7.7 万～8.4 万美元**（稀疏独热特征遇到冷门/极端样本时在 `log1p` 空间容易大幅外推失真）；而 `GradientBoosting` 与 `LightGBM` 交叉验证稳定且均方根误差最优，`XGBoost` 默认参数虽在训练集明显过拟合（Train RMSE `351.49` vs CV RMSE `31,372.98`），经 `RandomizedSearchCV`（50 次随机搜索 + 5 折交叉验证）约束树深与加大正则化后在验证集反超；
   - 最终选取调优后的 **GradientBoosting + LightGBM + XGBoost** 在 `log1p` 空间等权（`0.3333 : 0.3333 : 0.3334`）融合。



## 结果

---



### 独立测试集最终对比（292 套房屋）

|                  Model |       RMSE |        MAE |     R2 |
| ---------------------: | ---------: | ---------: | -----: |
| GB_LGB_XGB_Blend_Final | 26967.6324 | 15352.1395 | 0.9052 |
|          XGBoost_Final | 27089.9442 | 15878.6289 | 0.9043 |
| GradientBoosting_Final | 27540.8957 | 16316.2829 | 0.9011 |
|         LightGBM_Final | 28779.4775 | 15695.1175 | 0.8920 |



## 未来可改进方向

---



1. 模型融合方面：树模型难以突破对高房价的准确预测，在解决特征共线性并对长尾数值做 log 变换后，再引入线性模型做 Stacking 堆叠，这样模型就兼顾准确性和高价房的预测能力
2. 增加数据量：通过观察学习曲线发现训练样本只有增加至700条时，三个模型的验证集RMSE依旧在往下掉 ，所以增加30万美元以上的高价房可以进一步缩减模型的误差
3. 补充有价值的特征工程：模型对于高价房预测不准，可以根据高价房来制造一些专属的特征来帮助模型有效学习；同时衍生特征和原始特征之间会产生特征共线性导致线性模型的预测不准



