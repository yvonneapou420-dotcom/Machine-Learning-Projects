# Machine-Learning-Projects

端到端机器学习实战项目合集，聚焦**传统表格数据建模与工程化落地**，涵盖**回归预测**与**多分类任务**两大基础场景。每个项目均在单个 Jupyter Notebook 中完整走通“数据探索（EDA）→ 防泄露特征工程与预处理流水线 → 多模型对比与交叉验证调优 → SHAP 可解释性分析 → FastAPI 接口封装与自动化测试”全流程。

> **重点推荐阅读**：[`01_House Price Prediction`（房价预测回归项目）](./01_House%20Price%20Prediction/README.md)

## 项目一览

| 序号 | 项目名称 | 任务类型 | 数据集与规模 | 最终选定模型 | 独立测试集核心指标 | 项目入口 |
| :---: | :--- | :---: | :--- | :--- | :--- | :--- |
| 01 | **房价预测（House Price Prediction）** | 回归 | Ames Housing（`1,460` 条，79 个原始特征） | `GradientBoosting` + `LightGBM` + `XGBoost` 等权融合（`0.3333 : 0.3333 : 0.3334`） | `RMSE = 26,967.63 美元` · `MAE = 15,352.14 美元` · `R² = 0.9052` | [查看详情](./01_House%20Price%20Prediction/README.md) · [Notebook](./01_House%20Price%20Prediction/return.ipynb) |
| 02 | **睡眠障碍分类（Sleep Disorder Classification）** | 三分类 | Sleep Health and Lifestyle（`374` 条，13 列特征） | 网格搜索随机森林 `RF_GridSearch(best)` | `Accuracy = 0.9381` · `Macro-F1 = 0.9103` · `ROC-AUC = 0.9542` | [查看详情](./02_Sleep_Disorder_Classification/README.md) · [Notebook](./02_Sleep_Disorder_Classification/class.ipynb) |

## 快速开始

1. 克隆仓库到本地：
   ```bash
   git clone https://github.com/Yvonneapou420-dotcom/Machine-Learning-Projects.git
   cd Machine-Learning-Projects
   ```
2. 进入目标项目文件夹（推荐从 `01_House Price Prediction` 开始），按对应项目 `README.md` 中的数据集要求准备好本地 CSV 文件。
3. 使用 Jupyter Notebook / VS Code / JupyterLab 依次运行对应 `.ipynb` 文件，即可完整复现数据分析、模型训练、评估图表与 FastAPI 服务构建及测试流程。
