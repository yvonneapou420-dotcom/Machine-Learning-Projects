# 😴 Sleep Disorder Classification & FastAPI Deployment

基于 **Sleep Health and Lifestyle Dataset（睡眠健康与生活方式数据集）** 的端到端机器学习三分类与推理服务封装项目。项目在单个教学实践 Notebook（[`机器学习分类项目教学版不含注释.ipynb`](机器学习分类项目教学版不含注释.ipynb)）中完整走通了**数据探索（EDA）、防泄漏预处理流水线、特征工程、不平衡处理与特征选择实验、多模型对比与配对 t 检验、网格/随机搜索调参、概率校准与阈值调优、SHAP 可解释性、公平性与鲁棒性测试，以及模型导出与 FastAPI 服务自动化验收**全流程。

> **免责声明**：原始数据集样本量较小（共 `374` 条记录），本项目结论与接口仅用于机器学习教学与工程流程演示，**不可直接用于临床医疗决策**。

---

## ✨ 项目亮点

- **全流程防数据泄漏工程规范**：严格在划分训练集（`261` 条）与独立测试集（`113` 条）之后再执行任何拟合类操作；将无状态行级特征工程（`fe_ratio_features`、`fe_age_bins`）与 `ColumnTransformer` 预处理统一封装进 `make_full_pipe` 流水线，确保交叉验证、调参与最终推理口径完全一致。
- **严谨的模型选型与统计学验证**：横向对比 `Dummy` 基线与 `LightGBM`、`XGBoost`、`LogisticRegression`、`RandomForest`、`SVM_rbf`、`DecisionTree` 6 类模型，结合 5 折分层交叉验证与配对 `t` 检验（`t = 2.381, p = 0.0759`，头部模型无显著统计差异），最终综合泛化提升、无额外树库部署依赖与可解释性，选定 **网格搜索调优后的随机森林 `RF_GridSearch(best)`** 作为交付模型（独立测试集 **Accuracy = 0.9381**、**Macro-F1 = 0.9103**、**ROC-AUC = 0.9542**）。
- **概率可信度与模型可信度双维度检验**：
  - 结合 `CalibratedClassifierCV`（Platt Sigmoid / Isotonic 校准，Brier 降至 `0.0362`）与各类别 PR 曲线最优阈值分析；
  - 集成全局特征重要性、分类别 SHAP 条形图与单样本瀑布图局部解释；
  - 开展按 `Gender` 分组的公平性审计，以及注入高斯噪声（`σ` 高达 `0.20`）与模拟 `Occupation` 缺失的工程鲁棒性测试。
- **开箱即用的 FastAPI 推理封装**：Notebook 末尾自动导出序列化流水线 `sleep_disorder_end2end.joblib`、标签编码器、元数据 `meta.json` 与推理入口 `app.py`，并在 Notebook 内直接启动服务完成 3 组典型画像的 HTTP 自动化测试。

---

## 📁 目录结构

```text
02_Sleep_Disorder_Classification/
├── 机器学习分类项目教学版不含注释.ipynb    # 完整建模、分析、导出与 API 自动化测试 Notebook
├── README.md                               # 项目说明文档
└── model_artifacts/                        # 运行 Notebook 第 21 节后自动生成的产物目录
    ├── sleep_disorder_end2end.joblib       # 端到端推理流水线（含特征工程 + 预处理 + RF 模型）
    ├── target_label_encoder.joblib         # 目标变量标签编码器（Insomnia / None / Sleep Apnea）
    ├── meta.json                           # 模型版本、特征清单、类别与测试集评估指标元数据
    └── app.py                              # 自动生成的 FastAPI 推理服务脚本
```

---

## 📊 数据集与预测任务

### 1. 任务定义

根据个人的基础属性、睡眠习惯、生活方式与生理指标，预测其睡眠障碍类别（**三分类问题**）：

| 类别标签 | 编码 (`LabelEncoder`) | 业务含义 | 总样本数 | 训练集 (70%) | 测试集 (30%) |
| :--- | :---: | :--- | :---: | :---: | :---: |
| `Insomnia` | `0` | 失眠症（难以入睡或维持睡眠） | 77 | 54 | 23 |
| `None` | `1` | 无明显睡眠障碍（原始 CSV 中为 `NaN`） | 219 | 153 | 66 |
| `Sleep Apnea` | `2` | 睡眠呼吸暂停（睡眠期间呼吸中断风险） | 78 | 54 | 24 |
| **合计** | — | — | **374** | **261** | **113** |

### 2. 数据字段说明（原始数据 `374 × 13`）

| 原始列名 (`CSV`) | 数据类型 | 取值范围 / 说明 | 清洗与处理方式 |
| :--- | :---: | :--- | :--- |
| `Person ID` | `int64` | 1–374 唯一标识符 | 无预测意义，直接删除 |
| `Gender` | `str` | 性别（`Male` / `Female`） | 众数填充 + One-Hot 编码 |
| `Age` | `int64` | 年龄（27–59 岁，均值 42.18） | 中位数填充 + 标准化，并衍生 `age_group` |
| `Occupation` | `str` | 职业类别 | 众数填充 + One-Hot 编码（`handle_unknown='ignore'`） |
| `Sleep Duration` | `float64` | 每日睡眠时长（5.8–8.5 小时，均值 7.13） | 中位数填充 + 标准化 |
| `Quality of Sleep` | `int64` | 主观睡眠质量评分（4–9 分，均值 7.31） | 中位数填充 + 标准化 |
| `Physical Activity Level` | `int64` | 身体活动水平（30–90，均值 59.17） | 中位数填充 + 标准化 |
| `Stress Level` | `int64` | 主观压力水平评分（3–8 分，均值 5.39） | 中位数填充 + 标准化 |
| `BMI Category` | `str` | BMI 类别 | 将 `'Normal Weight'` 统一合并为 `'Normal'` 后编码 |
| `Blood Pressure` | `str` | 血压字符串（如 `"126/83"` mmHg） | 拆分为数值列 `systolic_bp` 与 `diastolic_bp` 后删除原列 |
| `Heart Rate` | `int64` | 心率（65–86 bpm，均值 70.17） | 检出 15 个 IQR 异常值（保留生理波动）+ 标准化 |
| `Daily Steps` | `int64` | 每日步数（3000–10000 步，均值 6816.84） | 中位数填充 + 标准化 |
| `Sleep Disorder` | `str` | 目标标签（155 条非空，219 条缺失） | 缺失值填充为 `'None'`，经 `LabelEncoder` 编码 |

---

## 🛠️ 核心工程设计与建模流水线

### 1. 数据清洗与防泄漏特征工程

1. **行级确定性清洗**：填充目标列 `'None'`、删除 `Person ID`、拆分血压为 `systolic_bp`（收缩压）与 `diastolic_bp`（舒张压）、合并 `BMI Category` 同义标签，全程无全局统计量依赖。
2. **先划分后拟合**：按 `70% / 30%` 分层抽样划分训练集与测试集（`RANDOM_STATE = 42`），`LabelEncoder` 与 `ColumnTransformer` 仅在训练集上 `fit`。
3. **6 个无状态衍生特征**（由 `FunctionTransformer` 封装在 Pipeline 最前端）：
   - `stress_sleep_ratio`：`Stress Level / (Quality of Sleep + 1)`（压力与睡眠质量比）
   - `sleep_step_ratio`：`Sleep Duration / (Daily Steps / 1000 + 1)`（睡眠时长与步数比）
   - `cv_risk`：`systolic_bp / Heart Rate`（心血管负荷比，心率为 0 时置 `NaN` 交由中位数填充）
   - `high_stress`：`Stress Level >= 7` 二值标志位
   - `sleep_deprived`：`Sleep Duration < 6` 睡眠不足标志位
   - `age_group`：按固定边界 `[0, 30, 45, 100]` 划分年龄段（`0 / 1 / 2`）
4. **预处理 `ColumnTransformer`**：`15` 个数值特征经过中位数填充与 `StandardScaler`，`3` 个类别特征经过众数填充与 `OneHotEncoder(handle_unknown='ignore')`，编码后总计 **`31` 维**特征。

### 2. 不平衡处理与特征选择实验（5 折分层 CV）

在训练集上使用 `RandomForestClassifier(n_estimators=200)` 进行 5 折分层交叉验证对比：
- **不平衡策略**：无处理 `macro-F1 = 0.8433 ± 0.0298`、`SMOTE` 过采样 `0.8433 ± 0.0298`、`class_weight='balanced'` `0.8041 ± 0.0352`。
- **特征选择**：基于 `SelectFromModel(..., threshold='median')` 保留 `16 / 31` 维特征后 CV `macro-F1 = 0.8384 ± 0.0346`，略低于全特征，故最终流水线保留完整 `31` 维特征。

---

## 📈 模型对比与实验结果

### 1. 训练集 5 折分层交叉验证对比

| 模型 | CV Macro-F1 (Mean ± Std) | 说明 |
| :--- | :---: | :--- |
| `LogisticRegression` | `0.8910 ± 0.0394` | 交叉验证均值最高 |
| `SVM_rbf` | `0.8666 ± 0.0275` | 与第一名配对 t 检验 `t=1.786, p=0.1486`（无显著差异） |
| `LightGBM` | `0.8650 ± 0.0250` | 梯度提升树模型 |
| **`RF_GridSearch (best)`** | **`0.8639`** | 网格搜索调参后（`max_depth=4, min_samples_leaf=2, n_estimators=300`） |
| `RF_RandomizedSearch` | `0.8530` | 随机搜索调参后（50 组候选，250 fits） |
| `XGBoost` | `0.8421 ± 0.0391` | 默认参数对比 |
| `RandomForest` | `0.8421 ± 0.0294` | 默认随机森林（调参前） |
| `DecisionTree` | `0.8110 ± 0.0263` | 单棵决策树 |

### 2. 全模型测试集汇总对比（113 条独立样本）

| 模型 | Test Accuracy | Test Macro-F1 | Test Weighted-F1 | 备注 |
| :--- | :---: | :---: | :---: | :--- |
| `LightGBM` | `0.9469` | `0.9243` | `0.9469` | 多模型对比 |
| `XGBoost` | `0.9469` | `0.9243` | `0.9469` | 多模型对比 |
| `LogisticRegression` | `0.9381` | `0.9153` | `0.9385` | 多模型对比 |
| `RandomForest` | `0.9381` | `0.9152` | `0.9384` | 多模型对比 |
| `SVM_rbf` | `0.9381` | `0.9104` | `0.9383` | 多模型对比 |
| **`RF_GridSearch(best)`** | **`0.9381`** | **`0.9103`** | **`0.9382`** | **★ 最终选定部署模型** |
| `RF_RandomizedSearch` | `0.9292` | `0.9004` | `0.9292` | 调参对比 |
| `DecisionTree` | `0.9115` | `0.8783` | `0.9123` | 多模型对比 |
| `Dummy(most_frequent)` | `0.5841` | `0.2458` | `0.4307` | 多数类基线 |

> **为什么选择 `RF_GridSearch(best)`？**
> 1. **统计等价性**：与测试集表现最优的 `XGBoost` 在训练集 5 折 CV 上做配对 t 检验，结果 `t = 2.381, p = 0.0759`（无显著差异），同时网格搜索相比默认随机森林带来了真实的泛化提升（CV 从 `0.8421` 升至 `0.8639`）；
> 2. **工程与可信优势**：完全基于标准 `scikit-learn`，部署时无需引入 `xgboost` / `lightgbm` 等额外依赖，对小样本超参敏感度低，且原生兼容 `TreeExplainer` 特征解释。

### 3. 最终模型一次性测试集精细评估 (`RF_GridSearch(best)`)

- **各类别分类报告**：
  - `Insomnia` (`support=23`)：Precision `0.91` / Recall `0.87` / F1 `0.89`（错误率 `13.04%`，3 例误判为 `Sleep Apnea`）
  - `None` (`support=66`)：Precision `0.98` / Recall `0.98` / F1 `0.98`（错误率 `1.52%`，1 例误判为 `Sleep Apnea`）
  - `Sleep Apnea` (`support=24`)：Precision `0.84` / Recall `0.88` / F1 `0.86`（错误率 `12.50%`，2 例误判为 `Insomnia`，1 例误判为 `None`）
- **综合指标**：`Balanced Accuracy = 0.9098`、`MCC = 0.8919`、`Cohen's Kappa = 0.8917`、`ROC-AUC (OvR macro) = 0.9542`、`Average Precision = 0.9102`（测试集共预测错误 **7** 条，总错误率 **6.19%**）。

---

## 🔍 概率校准、可解释性与公平性/鲁棒性

1. **概率校准与阈值优化**：
   - 经 `CalibratedClassifierCV(..., cv=5)` 校准后，`sigmoid (Platt)` 取得 `macro-F1 = 0.9004, Brier = 0.0404`；`isotonic` 取得 `macro-F1 = 0.9104, Brier = 0.0362`。
   - 基于 Platt 校准概率的 PR 曲线最优分类阈值：`Insomnia = 0.35`（Recall `0.91` / Prec `0.95`）、`None = 0.61`（Recall `0.98` / Prec `0.98`）、`Sleep Apnea = 0.50`（Recall `0.88` / Prec `0.91`）。
2. **可解释性（特征重要性 + SHAP）**：
   - 随机森林基于不纯度的前排重要特征：`systolic_bp`（`0.1182`）、`diastolic_bp`（`0.1151`）、`BMI Category_Overweight`（`0.0983`）、`BMI Category_Normal`（`0.0924`）、`Age`（`0.0818`）、`Sleep Duration`（`0.0736`）、`Physical Activity Level`（`0.0646`）、`Occupation_Nurse`（`0.0637`）、`sleep_step_ratio`（`0.0485`）。
   - 使用 `shap.TreeExplainer` 分别输出三类障碍的全局特征贡献条形图，以及测试集第 1 个样本被判为 `Sleep Apnea` 的局部瀑布图（`shap.plots.waterfall`）。
3. **公平性与鲁棒性测试**：
   - **性别公平性**：女性组（`n=56`）三类召回分别为 `0.83 / 0.96 / 0.95`；男性组（`n=57`）`Insomnia` 召回 `0.91`、`None` 召回 `1.00`，但 `Sleep Apnea` 召回仅为 **`0.50`**（该子群体在测试集中仅有 `4` 条样本，是当前模型的最主要局限）。
   - **高斯噪声鲁棒性**：向 `Sleep Duration`、`Heart Rate`、`Daily Steps` 注入不同强度噪声，`σ=0.05` 时 `macro-F1 = 0.9103`，`σ=0.10` 时为 `0.8962`，`σ=0.20` 时仍保持 `0.8999`。
   - **未知类别容错**：将测试集 `Occupation` 全部替换为 `'Unknown'` 后，`macro-F1` 仅微降至 `0.8962`。

---

## 🚀 环境准备与运行部署

### 1. 运行 Notebook

1. **安装核心依赖**（Notebook 使用 Python 3.11 环境）：

```bash
pip install numpy pandas matplotlib seaborn scikit-learn scipy imbalanced-learn xgboost lightgbm shap joblib fastapi uvicorn pydantic requests
```

2. **配置数据集路径**：Notebook 第 1 节中的 `DATA_PATH` 默认指向作者本地路径，运行前请修改为本地实际存放 `Sleep_health_and_lifestyle_dataset.csv` 的路径。
3. **顺序执行所有单元**：执行完毕后会在当前目录自动生成 `model_artifacts/` 文件夹及其中的模型与服务文件，并运行末尾代码单元中的内嵌联调测试。

### 2. 独立启动 FastAPI 服务

在生成 `model_artifacts/` 后，于项目根目录下运行：

```bash
uvicorn model_artifacts.app:app --host 127.0.0.1 --port 8000 --reload
```

> **提示**：第 21 节导出的 `model_artifacts/app.py` 暴露了 `POST /predict` 接口（默认加载相对路径 `model_artifacts/sleep_disorder_end2end.joblib`）；若需查看交互式文档，启动后访问 `http://127.0.0.1:8000/docs`。Notebook 最后一个代码单元内联启动的验收脚本还额外提供了 `GET /health` 探活端点。

### 3. API 调用示例

```python
import requests

url = "http://127.0.0.1:8000/predict"
payload = {
    "Gender": "Male",
    "Age": 35,
    "Occupation": "Software Engineer",
    "Sleep_Duration": 5.5,
    "Quality_of_Sleep": 4,
    "Physical_Activity_Level": 30,
    "Stress_Level": 8,
    "BMI_Category": "Overweight",
    "systolic_bp": 135,
    "diastolic_bp": 88,
    "Heart_Rate": 85,
    "Daily_Steps": 3000,
}

resp = requests.post(url, json=payload)
print(resp.json())  # 示例返回: {'label': 'Sleep Apnea'}
```

Notebook 末尾自动化验收测试的 3 组典型画像及预测结果：
- 压力大、睡眠少、心率偏高的上班族 → `{'label': 'Sleep Apnea'}`
- 作息规律、运动量大、指标正常的健康人 → `{'label': 'None'}`
- 肥胖、极低运动量、睡眠质量极差人群 → `{'label': 'Sleep Apnea'}`
