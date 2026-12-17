# 睡眠障碍智能风险筛查系统（企业级 MLOps 生产落地版）

[![Python](https://img.shields.io/badge/Python-3.11.18-blue.svg)](#1-快速开始)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-orange.svg)](#4-模型选型校准与单次盲测实证)
[![XGBoost](https://img.shields.io/badge/XGBoost-3.2.0-green.svg)](#4-模型选型校准与单次盲测实证)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.165.0-009688.svg)](#6-在线服务离线-cli-与容器化部署)
[![Tests](https://img.shields.io/badge/unittest-6%2F6%20passed-brightgreen.svg)](#7-自动化测试与质量门禁)

> **合规与源码保护声明**
> 1. 本项目为全新重构编写的生产落地工程，**未修改**任何原始教学 Notebook 与原始数据集。
> 2. 训练集仅包含 374 条调查/体征样本且存在同特征标签冲突，**所有预测结果、风险分级与归因解释仅用于健康管理初步筛查与 MLOps 工程流程示范，严禁用于真实临床诊断或医疗决策**。

---

## 1. 原始教学版与完整落地项目的核心差距（12 大维度全补齐）

对比原始教学版 Notebook（`机器学习分类项目教学版不含注释.ipynb`）与真正可交付、可审计、可上线运行的机器学习系统，本项目诊断并工程化补齐了以下 **12 项关键差距**：

| 序号 | 差距维度 | 原始教学版问题 / 上线隐患 | 本项目工程化补齐方案 |
| :--- | :--- | :--- | :--- |
| **1** | **重复样本与标签冲突数据泄漏** | 374 条样本剔除 `Person ID` 后**仅 109 种唯一特征画像**（242 行完全重复、265 行特征重复、22 组画像共 128 行存在同特征不同标签冲突）；直接随机切分造成严重跨集特征泄漏，准确率被虚高估计 | `validate_cleaned_dataframe` 自动审计重复画像与冲突标签，并测算理论 Bayes 准确率上限（**0.9332**）；采用 `StratifiedGroupKFold` 按特征画像签名分组隔离开发集（299 行 / 87 画像）与盲测集（75 行 / 22 画像），实现 **0 画像跨集泄漏** |
| **2** | **盲测集反复偷看与阈值过拟合** | 口头声明“测试集只用一次”，实际在模型对比、概率校准、相关性/噪音分析甚至 **PR 最优阈值搜索**阶段多次复用 `X_test`，造成超参和阈值对测试集隐式过拟合 | 锁定 `X_test_holdout` 直至第 7.3 节**首次且唯一一次盲测**；特征消融、模型筛选、超参搜索、概率校准与多分类策略乘子优化**全部在开发集 OOF（Out-of-Fold）上完成** |
| **3** | **跨进程 `joblib` 反序列化崩溃** | 使用 `FunctionTransformer(fe_ratio_features)` 将 Notebook `__main__` 命名空间的函数序列化进模型文件；独立进程运行 `uvicorn` 会直接报错 `AttributeError` | 抽离独立可导入包 `src/sleep_ml/`，以继承 `BaseEstimator, TransformerMixin` 的 `SleepFeatureEngineer` 替代裸函数，并在**独立无上下文子进程**测试加载预测通过 |
| **4** | **Training-Serving Skew（训练/服务口径不一致）** | 训练脚本拆分 `Blood Pressure` 并合并 `Normal Weight -> Normal`，但原 `app.py` 要求调用方手动传 `systolic_bp/diastolic_bp` 且未清洗 `Normal Weight`，导致线上特征全零错编码 | 抽象唯一可信清洗模块 `src/sleep_ml/cleaning.py` 供训练、API 与 CLI 共用；同时兼容 `Blood_Pressure` 字符串或数值血压、自动标准化性别/BMI/空白符、强制校验 `systolic_bp > diastolic_bp` |
| **5** | **特征工程缺乏消融与稀有职业稀疏保护** | 构造 7 个比值/分箱衍生特征却未验证是否增益；未约束 `Occupation` 中仅 1~4 例的极罕见职业（`Manager=1`, `Sales Representative=2`, `Scientist=4`, `Software Engineer=4`）；存在 Age 上界截断隐患 | 用 Group-Safe OOF 跑完 `12` 组消融实验 + `SelectFromModel` 对照，实证 `use_engineered_features=False` 且 `OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5)` 泛化与校准更优；保留可开关架构便于后续大样本启用 |
| **6** | **单模型调参且校准/保存自相矛盾** | 仅对随机森林调参；第 15 步显示 `isotonic` 最优、第 16 步却切换 `sigmoid`、最终保存未校准且包含冗余搜索历史的 `GridSearchCV` 对象 | 对 `LogisticRegression` / `RandomForest` / `LightGBM` / `XGBoost` 四大家族统一做 Group-Safe CV 超参调优；用 OOF `LogLoss` / `Brier` / `ECE` 实证选定 `XGBoost_Tuned + Platt_Sigmoid`，分别导出紧凑预测管道与解释专用基模型管道 |
| **7** | **小样本评估缺乏置信区间与严谨统计** | 小样本单次切分随机波动大（原测试集仅 113 条，其中男性呼吸暂停仅 4 例），且存在打印将 LightGBM 分数误写为 RF 得分的硬编码笔误 | 所有关键指标均通过程序动态汇总，补充 **1000 次 Bootstrap 95% 置信区间**、Balanced Accuracy、MCC、Kappa、LogLoss、Brier、ECE、OvR Macro ROC-AUC 与 PR-AUC |
| **8** | **缺乏数据契约与线上漂移监测** | 硬编码本地桌面文件路径，缺少数值/枚举边界契约与线上分布偏移监控能力 | 支持 `SLEEP_DATA_PATH` 环境变量覆盖；通过 `NUMERIC_BOUNDS` 校验输入边界；固化 `drift_baseline.json`，实现 **PSI（群体稳定性指标）+ KS 检验**双指标批处理漂移检测 |
| **9** | **FastAPI 服务工程完备度不足** | 原模板缺少 `/health`、`/metadata`、批量接口、概率风险分层、人工复核提示、单样本 SHAP 归因与请求审计日志 | 构建生产级 `app/main.py`：`lifespan` 生命周期预加载、`/health`、`/metadata`、`/predict`、`/predict/batch`、支持 `balanced / screening / standard` 三模式、越界告警与 `logs/predictions.jsonl` 审计日志 |
| **10** | **无离线 CLI、依赖锁定与容器交付** | 仅在 Notebook 内启动线程并用 Windows 专属 `taskkill` 强杀端口，无独立批量推理工具与可移植镜像定义 | 交付独立 `predict_cli.py`、精确版本锁定的 `requirements.txt`、非 root 用户的 `Dockerfile` 与 `.dockerignore`（内置 `/health` `HEALTHCHECK`） |
| **11** | **缺乏自动化质量门禁与测试套件** | 仅含少量手工 `assert` 与本地 JSON 示例，无测试集、无性能 SLA 基准校验 | 内置 **5 项上线质量门禁 (`QUALITY_GATE`)** 与 `tests/test_production.py`（6 项自动化单测/集成测试，覆盖清洗契约、独立子进程反序列化、P95 < 50ms SLA、极端异常输入、FastAPI 200/422、PSI 漂移检测） |
| **12** | **缺乏实验台账、公平性缓解机制与 Model Card** | 发现男性呼吸暂停召回低后未跟进分层诊断或安全兜底策略，缺少模型说明与实验谱系台账 | 全过程自动落盘 `experiment_log.csv`（34 条可追溯记录）、`meta.json`（含产出文件 SHA256 与运行环境指纹）、`model_card.md` 与 `confidence < 0.60` 低置信/越界强制人工复核兜底机制 |

---

## 2. 项目结构

```text
sleep_disorder_mlops/
├── sleep_disorder_production_mlops.ipynb   # 端到端可复现 MLOps 主 Notebook（含完整运行输出、图表与导出逻辑）
├── README.md                               # 本项目工程说明、实验实证与部署手册
├── requirements.txt                        # 精确锁定版本的核心依赖清单（Python 3.11 环境验证通过）
├── Dockerfile                              # 非 root 运行用户 + 健康检查的生产级容器镜像定义
├── .dockerignore                           # 容器构建上下文排除清单
├── predict_cli.py                          # 离线批量推理 + PSI 数据漂移检测命令行工具
├── src/
│   └── sleep_ml/                           # 训练与在线推理共享工程包（消除 __main__ pickle 隐患与口径漂移）
│       ├── __init__.py
│       ├── config.py                       # 全局版本、字段契约、NUMERIC_BOUNDS、QUALITY_GATE 与合规声明
│       ├── cleaning.py                     # clean_raw_features / build_feature_signature / validate_cleaned_dataframe
│       ├── transformers.py                 # SleepFeatureEngineer / build_preprocessor / make_full_pipeline
│       ├── metrics.py                      # 多分类评估、ECE、OOF 乘子优化、Bootstrap CI、PSI/KS 漂移检测
│       └── predictor.py                    # SleepDisorderPredictor（加载推理/归因管道、双模式、风险分层、SHAP 归因）
├── app/
│   ├── __init__.py
│   └── main.py                             # FastAPI 服务（lifespan /health /metadata /predict /predict/batch + JSONL 日志）
├── tests/
│   ├── __init__.py
│   └── test_production.py                  # 6 项端到端 unittest 自动化测试（含子进程加载与 TestClient 集成验证）
├── logs/
│   └── predictions.jsonl                   # 在线推理结构化审计日志（测试运行期间自动追加生成）
└── model_artifacts/                        # 质量门禁通过后自动固化的全部模型与治理产物
    ├── sleep_disorder_pipeline.joblib      # 最终校准后端到端预测 Pipeline（CalibratedClassifierCV + Platt Sigmoid）
    ├── explainer_pipeline.joblib           # 用于 SHAP TreeExplainer 的未校准基模型 Pipeline
    ├── target_label_encoder.joblib         # 类别编码器（Insomnia=0, None=1, Sleep Apnea=2）
    ├── decision_policy.json                # balanced / screening 类别乘子、0.60 人工复核阈值、风险分层规则
    ├── drift_baseline.json                 # 开发集 299 条样本的十分位分箱与类别分布基准快照
    ├── experiment_log.csv                  # 全流程 34 条实验台账（消融 / Dummy / 不平衡策略 / 7 模型 / 调优 / 校准 / 盲测）
    ├── meta.json                           # 模型元数据、Bayes 上界、OOF 与盲测全指标、95% CI、SHA256 校验和
    └── model_card.md                       # 自动化生成的模型治理卡
```

---

## 3. 数据质检与统计显著性洞察

- **样本规模与重复审计**（原始数据集共 374 行、13 列，除 `Sleep Disorder` 有 219 条空值映射为 `"None"` 外其余列零缺失）：
  - 剔除 `Person ID` 后**仅有 109 种唯一特征画像**；
  - 存在 **242 行**（特征 + 标签完全相同）重复记录与 **265 行**特征完全重复记录；
  - 存在 **22 组特征画像**（涉及 **128 行**样本）出现“特征完全相同但真实睡眠障碍标签不同”的客观重叠（例如部分护士/医生/销售/工程师相同问卷体征下同时包含 `Sleep Apnea`、`Insomnia` 或 `None`）；
  - 基于同画像多数投票测算，**任何确定性特征分类器在该数据集上的理论 Bayes 准确率上限为 `0.9332`（349/374）**。
- **Group-Safe 防泄漏切分效果**：
  - 使用 `StratifiedGroupKFold` 按特征画像分离出 **开发集 299 行（87 种唯一画像）** 与 **盲测集 75 行（22 种唯一画像）**，**开发集与盲测集画像交集 = 0**。
  - 作为对比，原教学版采用的传统随机分层 70/30 切分中，测试集高达 **60 种特征画像直接同时存在于训练集**，致使随机切分虚高 Macro-F1 达到 **`0.9103`**。
- **EDA 统计显著性检验**（Chi-Square / Kruskal-Wallis）：全部 12 项原始清洗特征均与 `Sleep Disorder` 显著相关（`p < 0.01`），其中关联最强的前 4 项为 `Occupation`（`p = 7.48e-77`）、`BMI Category`（`p = 5.59e-52`）、`diastolic_bp`（`p = 1.19e-46`）与 `systolic_bp`（`p = 2.38e-45`）。

---

## 4. 模型选型、概率校准与单次盲测实证

### 4.1 开发集 OOF（Zero-Leakage Group-Safe CV）实验结论

1. **特征工程与稀缺编码消融（12 组 + 2 组 `SelectFromModel`）**：
   - 在无画像泄漏 CV 下，保留 12 个清洗基础特征 + 合并样本 `< 5` 罕见职业（`USE_ENGINEERED_FEATURES = False`, `ohe_min_frequency = 5`）表现最稳健：例如 `LogReg` OOF Macro-F1 从 `0.8541` 提升至 `0.8573`，且避免共线比值特征在小样本下引入额外树分裂方差（详见 `model_artifacts/experiment_log.csv`）。
2. **不平衡处理对照**：
   - 在 `RF` 上对比 `RF_None`（OOF Macro-F1=`0.8514`, LogLoss=`0.4566`）、`RF_BalancedWeight`（Macro-F1=`0.8514`, LogLoss=`0.4933`）与 `RF_SMOTE`（Macro-F1=`0.8448`, LogLoss=`0.4708`），重采样与强平衡权重并未带来收益，反而劣化概率校准；因此不启用人为 SMOTE 过采样，改由 OOF 校准后的概率乘子调控决策倾向。
3. **7 类模型对比与 4 大家族超参调优（开发集 OOF）**：
   - Dummy（多数类）基线：`Accuracy = 0.5853`，`Macro-F1 = 0.2461`；
   - 调优后最优模型为 **`XGBoost_Tuned`**（`learning_rate=0.03, max_depth=3, n_estimators=80, subsample=1.0`）：开发集 OOF **`Macro-F1 = 0.8574`**、OOF **`Accuracy = 0.8896`**、OOF `LogLoss = 0.4452`。
4. **OOF 概率校准对比（验证小样本下 Isotonic 的过拟合风险）**：

| 校准方案 | OOF Accuracy | OOF Macro-F1 | OOF LogLoss | OOF Brier (Macro) | OOF ECE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Uncalibrated` | 0.8896 | 0.8574 | 0.4452 | 0.0700 | 0.0773 |
| **`Platt_Sigmoid`（最终选用）** | 0.8796 | 0.8439 | **0.4332** | **0.0688** | 0.0656 |
| `Isotonic` | 0.8863 | 0.8523 | 0.9859 | 0.0693 | 0.0468 |

> **工程结论**：`Isotonic` 在 299 条小样本上虽压低了分箱 ECE，却出现极端置信度过拟合（`LogLoss` 飙升至 `0.9859`）；`Platt_Sigmoid` 同步降低了 `LogLoss (0.4332)` 与 `Brier (0.0688)`，配合开发集 OOF 网格 + Nelder-Mead 搜索得到的平衡乘子 `[1.0, 0.6, 0.6]`（对应 `['Insomnia', 'None', 'Sleep Apnea']`），将 OOF Macro-F1 恢复并提升至 **`0.8523`**。

### 4.2 最终模型单次零泄漏盲测表现（`Holdout n = 75`）

最终模型 **`SleepDisorder_XGBoost_Tuned` + `Platt_Sigmoid`** 在全程锁仓的 `X_test_holdout`（22 个未见特征画像，共 75 人）单次实测表现如下：

| 类别 | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `Insomnia` | 0.79 | 0.94 | 0.86 | 16 |
| `None` | 0.96 | 1.00 | 0.98 | 44 |
| `Sleep Apnea` | 1.00 | 0.67 | 0.80 | 15 |

- **总体盲测指标与 95% Bootstrap 置信区间（1000 次重采样）**：
  - **Accuracy**：`0.9200`（95% CI: `0.8533 ~ 0.9733`，仅略低于 Bayes 理论上限 `0.9332`）
  - **Balanced Accuracy**：`0.8681`（95% CI: `0.7638 ~ 0.9531`）
  - **Macro-F1**：**`0.8783`**（95% CI: `0.7654 ~ 0.9611`；对照随机泄漏切分 `0.9103`）
  - **Weighted-F1**：`0.9165` | **MCC**：`0.8625` | **Cohen's Kappa**：`0.8570`
  - **LogLoss**：`0.2931` | **Brier (Macro)**：`0.0410` | **ECE**：`0.1301`
  - **ROC-AUC (OvR Macro)**：`0.9552`（95% CI: `0.8799 ~ 1.0000`）| **PR-AUC (Macro)**：`0.9550`

---

## 5. 公平性审计、鲁棒性与客观局限披露

1. **子群体不平衡与客观样本边界**：
   - 原始全量数据集中 `Male` 的 `Sleep Apnea` 阳性样本仅 11 例（集中在高冲突特征区，且与肥胖男性 `Insomnia`/`None` 重叠）；在开发集 OOF（仅 6 例男性 `Sleep Apnea`）中，不论默认 `balanced` 模式还是提升 `Insomnia`/`Sleep Apnea` 全局筛选乘子（`screening_multipliers=[1.35, 0.75, 1.35]`），全局概率乘子均未能提升这 6 例在开发集 OOF 的召回（Recall 均为 `0.0000`）。
   - **真正有效的防漏报兜底机制**：盲测集共错判 `6 / 75` 例（全部为男性，包含 `Sales Representative / Obese` 2 例、`Doctor / Obese` 2 例、`Lawyer / Normal` 2 例），其中前 4 例将 `Sleep Apnea` 误判为 `Insomnia` 的样本最大预测概率分别为 `0.597` 与 `0.429`——均被**低置信度人工复核门禁（`confidence < 0.60 -> needs_manual_review = True`）**精准拦截并转交人工审核。
2. **输入干扰与分布外鲁棒性（盲测集实测）**：
   - 全量替换为从未出现过的职业类别：Macro-F1 仍保持 **`0.8783`**（且自动附加罕见职业告警并将 `needs_manual_review` 设为 `True`）；
   - 高斯测量噪声加压：σ = 0.00 → 0.8783，σ = 0.05 → 0.8121，σ = 0.10 → 0.7013，σ = 0.20 → 0.6620。
3. **数据漂移检测（PSI）**：
   - 对 8 岁老龄化 + 压力 +2 + 步数下降 30% 的合成漂移批次，工具可准确触发 `Age (PSI=3.341)`、`Stress Level (PSI=5.854)`、`Daily Steps (PSI=11.068)` 等 `HIGH_DRIFT` 告警。

---

## 6. 在线服务、离线 CLI 与容器化部署

### 6.1 环境安装

```bash
# 方式 A：使用已有 Conda 环境并按锁定清单安装依赖
pip install -r requirements.txt
```

### 6.2 从 Notebook 端到端重新训练与生成全部代码产物

Notebook 默认读取 `SLEEP_DATA_PATH` 环境变量或预设数据集路径 `D:\Tloml-bb\人工智能\01机器学习\机器学习课程AI10班\分类项目\Sleep_health_and_lifestyle_dataset.csv`。完整执行一次 `sleep_disorder_production_mlops.ipynb` 将自动重新生成/刷新 `src/`、`app/`、`tests/`、`predict_cli.py`、`Dockerfile`、`requirements.txt` 与全部 `model_artifacts/`。

### 6.3 启动 FastAPI 在线预测服务

```bash
# 在项目根目录（sleep_disorder_mlops/）下启动：
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

可选环境变量：
- `ARTIFACTS_DIR`：自定义模型产物目录路径（默认 `./model_artifacts`）
- `PREDICTION_LOG_FILE`：结构化预测审计日志路径（默认 `./logs/predictions.jsonl`）

主要 API 端点：
- `GET /health`：返回服务状态、`model_loaded`、模型名称、版本与启动 UTC 时间
- `GET /metadata`：返回完整 `meta.json` 与 `decision_policy.json`
- `POST /predict?mode=balanced|screening|standard`：单条样本推理（支持传 `"Blood_Pressure": "135/88"` 或同时传 `"systolic_bp"` 与 `"diastolic_bp"`），自动校验生理合法性（失败返回 HTTP `422`）并输出：
  - `prediction_label`、`confidence`、`disorder_risk_score`、`risk_tier`（`Low` / `Moderate` / `High`）
  - `probabilities`（3 类校准概率）
  - `needs_manual_review` & `input_warnings`
  - `top_drivers`（基于 `explainer_pipeline.joblib` 计算的 Top-3 特征正向/负向驱动贡献）
  - `request_id`、`latency_ms`、`notice`（合规提示）
- `POST /predict/batch?mode=balanced|screening|standard`：单次最多 500 条批量预测，并附带 `drift_alerts` 批内 PSI 漂移告警列表。

请求示例（`curl` / PowerShell `Invoke-RestMethod` 均可）：

```json
POST /predict?mode=balanced
{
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
  "Daily_Steps": 3000
}
```

### 6.4 离线批量推理与漂移监控 CLI

```bash
python predict_cli.py --input path/to/batch_input.csv --output path/to/batch_predictions.csv --mode balanced
```

- 支持 `--mode` 参数：`balanced`（默认）、`screening`、`standard`；
- 支持 `--artifacts` 指定自定义模型产物目录；
- 输出 CSV 在原列基础上追加 `pred_label`、`confidence`、`disorder_risk_score`、`risk_tier`、`needs_manual_review`，并在控制台输出整批特征的 PSI `drift_alerts`。

### 6.5 Docker 容器化构建与运行

```bash
docker build -t sleep-disorder-mlops:2.0.0 .
docker run -d --name sleep-api -p 8000:8000 sleep-disorder-mlops:2.0.0
```

镜像基于 `python:3.11-slim`，默认使用非 root 用户 `appuser` 运行，内置每 30 秒访问 `http://127.0.0.1:8000/health` 的 `HEALTHCHECK`。

---

## 7. 自动化测试与质量门禁

### 7.1 质量门禁阈值（实测全部 `PASS`）

`src/sleep_ml/config.py` 中定义了 5 项硬性上线门禁，未通过则阻断产物固化：
- `min_cv_macro_f1 >= 0.80`（门禁校验 `XGBoost_Tuned` 基础 OOF Macro-F1 = `0.8574`；校准及乘子优化后 OOF = `0.8523`）
- `min_holdout_macro_f1 >= 0.78`（实测盲测 Macro-F1 = `0.8783`）
- `min_gain_over_dummy >= 0.45`（相对 Dummy 基线 `0.2461` 净增益 `+0.6322`）
- `max_brier_score <= 0.10`（实测盲测 Brier = `0.0410`）
- `max_p95_latency_ms <= 50.0 ms`（盲测单条推理实测 `32.85 ms`；独立预热 30 次压测无归因 `32.69 ms` / 含归因 `36.52 ms`）

### 7.2 运行自动化测试套件

```bash
python -m unittest discover -s tests -v
```

测试套件 `tests/test_production.py` 共包含 6 个用例，已全部实测通过（`Ran 6 tests in 4.660s - OK`）：
1. `test_01_cleaning_consistency_and_bmi_merge`：校验 `"Normal Weight" -> "Normal"`、大小写/空格清洗、血压解析与数据契约；
2. `test_02_subprocess_pickle_independence`：在全新独立 Python 子进程中加载 `.joblib` 完成预测，彻底验证无 `__main__` 依赖；
3. `test_03_single_inference_latency_sla`：预热后 30 次单样本推理 P95 延迟 `< 50.0 ms`；
4. `test_04_unseen_category_and_extreme_age_robustness`：验证未知职业（`Astronaut`）与高龄极端值触发告警和 `needs_manual_review=True`；
5. `test_05_fastapi_endpoints_and_validation`：验证 `/health`、`/metadata`、`/predict`（`balanced`/`screening` + SHAP `top_drivers`）、`/predict/batch` 与非法血压（收缩压 <= 舒张压）返回 `422`；
6. `test_06_drift_detector_flags_shifted_batch`：验证偏移批次数据可准确检出 PSI 漂移告警。
