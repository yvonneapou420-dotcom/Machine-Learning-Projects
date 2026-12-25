from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import os
from pathlib import Path
import threading
from typing import Any

import joblib
import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "house_price_blend.pkl"
MODEL_PATH = Path(os.environ.get("HOUSE_PRICE_MODEL_PATH", str(DEFAULT_MODEL_PATH)))

NON_NEGATIVE_COLS = {
    "LotFrontage", "LotArea", "MasVnrArea", "BsmtFinSF1", "BsmtFinSF2",
    "BsmtUnfSF", "TotalBsmtSF", "1stFlrSF", "2ndFlrSF", "LowQualFinSF",
    "GrLivArea", "BsmtFullBath", "BsmtHalfBath", "FullBath", "HalfBath",
    "BedroomAbvGr", "KitchenAbvGr", "TotRmsAbvGrd", "Fireplaces",
    "GarageCars", "GarageArea", "WoodDeckSF", "OpenPorchSF",
    "EnclosedPorch", "3SsnPorch", "ScreenPorch", "PoolArea", "MiscVal",
}
INTEGER_COLS = {
    "MSSubClass", "OverallQual", "OverallCond", "YearBuilt", "YearRemodAdd",
    "BsmtFullBath", "BsmtHalfBath", "FullBath", "HalfBath",
    "BedroomAbvGr", "KitchenAbvGr", "TotRmsAbvGrd", "Fireplaces",
    "GarageYrBlt", "GarageCars", "MoSold", "YrSold",
}
YEAR_COLS = {"YearBuilt", "YearRemodAdd", "YrSold"}
RATING_1_10_COLS = {"OverallQual", "OverallCond"}
IGNORABLE_META_KEYS = {"Id", "SalePrice", "SalePrice_log"}

# 占位定义（线上实际通过参数显式传入 bundle 中的配置，保证与训练代码完全同源）
NONE_COLS: list[str] = []
ZERO_COLS: list[str] = []
ENGINEERED_COLS: list[str] = []

_MODEL_STATE: dict[str, Any] = {"bundle": None, "executor": None}
_MODEL_LOCK = threading.Lock()
_EXECUTOR_LOCK = threading.Lock()


def get_model_bundle() -> dict[str, Any]:
    bundle = _MODEL_STATE.get("bundle")
    if bundle is None:
        with _MODEL_LOCK:
            bundle = _MODEL_STATE.get("bundle")
            if bundle is None:
                if not MODEL_PATH.exists():
                    raise RuntimeError(f"模型文件不存在: {MODEL_PATH}")
                bundle = joblib.load(MODEL_PATH)
                _MODEL_STATE["bundle"] = bundle
    return bundle


def get_predict_executor() -> ThreadPoolExecutor:
    executor = _MODEL_STATE.get("executor")
    if executor is None:
        with _EXECUTOR_LOCK:
            executor = _MODEL_STATE.get("executor")
            if executor is None:
                executor = ThreadPoolExecutor(max_workers=3, thread_name_prefix="house-predict")
                _MODEL_STATE["executor"] = executor
    return executor


def clean_and_engineer(
    X_input: pd.DataFrame,
    none_cols: list[str] | tuple[str, ...] | None = None,
    zero_cols: list[str] | tuple[str, ...] | None = None,
    engineered_cols: list[str] | tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """无状态、纯行级确定性清洗与特征工程逻辑（离线训练与线上推理共用同一份源码）"""
    X_out = X_input.copy()
    none_cols = NONE_COLS if none_cols is None else none_cols
    zero_cols = ZERO_COLS if zero_cols is None else zero_cols
    engineered_cols = ENGINEERED_COLS if engineered_cols is None else engineered_cols

    # 若之前已存在衍生列，先移除以保持函数幂等性
    X_out = X_out.drop(columns=list(engineered_cols), errors='ignore')

    # 结构性类别缺失填 'None'
    for col in none_cols:
        if col in X_out.columns:
            X_out[col] = X_out[col].fillna('None').astype(str)

    # 结构性数值缺失填 0
    for col in zero_cols:
        if col in X_out.columns:
            X_out[col] = pd.to_numeric(X_out[col], errors='coerce').fillna(0.0)

    # 辅助函数：在构造衍生特征时安全读取数值列，避免局部缺失引发 NaN/TypeError
    def _num(col_name: str) -> pd.Series:
        if col_name in X_out.columns:
            return pd.to_numeric(X_out[col_name], errors='coerce').fillna(0.0)
        return pd.Series(0.0, index=X_out.index)

    # 1. 房屋总面积
    X_out['TotalSF'] = _num('TotalBsmtSF') + _num('1stFlrSF') + _num('2ndFlrSF')

    # 2. 总浴室数量
    X_out['TotalBath'] = (
        _num('FullBath')
        + 0.5 * _num('HalfBath')
        + _num('BsmtFullBath')
        + 0.5 * _num('BsmtHalfBath')
    )

    # 3. 房屋使用年限
    X_out['HouseAge'] = _num('YrSold') - _num('YearBuilt')

    # 4. 房屋翻新年限
    X_out['RemodAge'] = _num('YrSold') - _num('YearRemodAdd')

    # 5. 室外活动面积
    X_out['TotalOutdoorSF'] = (
        _num('OpenPorchSF')
        + _num('EnclosedPorch')
        + _num('3SsnPorch')
        + _num('ScreenPorch')
        + _num('WoodDeckSF')
    )

    # 6. 是否有车库 / 是否有地下室
    X_out['HasGarage'] = (_num('GarageArea') > 0).astype(int)
    X_out['HasBsmt'] = (_num('TotalBsmtSF') > 0).astype(int)

    return X_out


def _is_missing(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, float) and np.isnan(val):
        return True
    if isinstance(val, str) and val.strip() == "":
        return True
    return False


def _validate_and_normalize_record(
    raw_record: dict[str, Any],
    bundle: dict[str, Any],
) -> tuple[dict[str, Any], int, list[str]]:
    if not isinstance(raw_record, dict) or len(raw_record) == 0:
        raise ValueError("features 不能为空，请至少传入部分有效房屋特征。")

    raw_feature_names: list[str] = bundle["raw_feature_names"]
    raw_feature_set = set(raw_feature_names)
    none_cols_set = set(bundle["none_cols"])
    zero_cols_set = set(bundle["zero_cols"])
    numeric_cols_set = set(bundle["numeric_cols_raw"])
    defaults: dict[str, Any] = bundle["feature_defaults"]
    categorical_options: dict[str, list[str]] = bundle.get("categorical_options", {})

    recognized_keys = [k for k in raw_record if k in raw_feature_set]
    if not recognized_keys:
        raise ValueError(
            "未识别到任何有效房屋特征字段，请调用 GET /model/info 查看支持的特征列表。"
        )

    ignored_unknown = [
        k for k in raw_record
        if k not in raw_feature_set and k not in IGNORABLE_META_KEYS
    ]

    normalized: dict[str, Any] = {}
    explicit_non_null: set[str] = set()

    for col in recognized_keys:
        val = raw_record[col]
        if _is_missing(val):
            if col in none_cols_set:
                normalized[col] = "None"
            elif col in zero_cols_set:
                normalized[col] = 0.0
            continue

        if col in numeric_cols_set:
            if isinstance(val, bool):
                raise ValueError(f"数值特征 '{col}' 不能为布尔值: {val!r}")
            try:
                num_val = float(val)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"数值特征 '{col}' 无法解析为数字: {val!r}") from exc

            if not np.isfinite(num_val):
                raise ValueError(f"数值特征 '{col}' 必须为有限数字: {val!r}")
            if col in NON_NEGATIVE_COLS and num_val < 0:
                raise ValueError(f"特征 '{col}' 不能为负数: {num_val}")
            if col in INTEGER_COLS and not num_val.is_integer():
                raise ValueError(f"整数特征 '{col}' 不能包含小数: {val!r}")
            if col in {"GrLivArea", "LotArea"} and num_val <= 0:
                raise ValueError(f"面积特征 '{col}' 必须大于 0: {num_val}")
            if col in RATING_1_10_COLS and not (1 <= num_val <= 10):
                raise ValueError(f"评分特征 '{col}' 取值必须在 1 到 10 之间: {num_val}")
            if col == "MoSold" and not (1 <= num_val <= 12):
                raise ValueError(f"出售月份 'MoSold' 必须在 1 到 12 之间: {num_val}")
            if col in YEAR_COLS and not (1800 <= num_val <= 2100):
                raise ValueError(f"年份特征 '{col}' 必须在 [1800, 2100] 范围内: {num_val}")
            if col == "GarageYrBlt" and num_val != 0 and not (1800 <= num_val <= 2100):
                raise ValueError(f"车库年份 'GarageYrBlt' 需为 0 或在 [1800, 2100] 范围内: {num_val}")

            normalized[col] = num_val
            explicit_non_null.add(col)
        else:
            if isinstance(val, (dict, list, tuple, set, bool)):
                raise ValueError(f"类别特征 '{col}' 必须为字符串或标量值: {val!r}")
            str_val = str(val).strip()
            allowed_opts = categorical_options.get(col)
            if allowed_opts is not None and str_val not in allowed_opts:
                preview = ", ".join(allowed_opts[:10]) + (" ..." if len(allowed_opts) > 10 else "")
                raise ValueError(
                    f"类别特征 '{col}' 取值不合法: {str_val!r}，允许取值参考: [{preview}]（完整列表见 GET /model/info）"
                )
            normalized[col] = str_val
            explicit_non_null.add(col)

    # ---------- 跨字段逻辑一致性校验与智能补全 ----------
    # 1. 年份时间先后校验：不能出现“未建成先出售”或“未建成先翻修”
    if "YearBuilt" in explicit_non_null and "YearRemodAdd" in explicit_non_null:
        if normalized["YearRemodAdd"] < normalized["YearBuilt"]:
            raise ValueError(
                f"年份特征冲突：翻修年份 YearRemodAdd ({normalized['YearRemodAdd']:g}) "
                f"不能早于建造年份 YearBuilt ({normalized['YearBuilt']:g})。"
            )
    if "YearBuilt" in explicit_non_null and "YrSold" in explicit_non_null:
        if normalized["YrSold"] < normalized["YearBuilt"]:
            raise ValueError(
                f"年份特征冲突：出售年份 YrSold ({normalized['YrSold']:g}) "
                f"不能早于建造年份 YearBuilt ({normalized['YearBuilt']:g})。"
            )

    if "YearBuilt" in explicit_non_null and "YearRemodAdd" not in normalized:
        normalized["YearRemodAdd"] = normalized["YearBuilt"]
    elif "YearRemodAdd" in explicit_non_null and "YearBuilt" not in normalized:
        if normalized["YearRemodAdd"] < float(defaults.get("YearBuilt", 1973.0)):
            normalized["YearBuilt"] = normalized["YearRemodAdd"]

    if "YrSold" not in normalized:
        ref_years = [
            float(defaults.get("YrSold", 2008.0)),
            float(normalized.get("YearBuilt", 0.0)),
            float(normalized.get("YearRemodAdd", 0.0)),
        ]
        normalized["YrSold"] = max(ref_years)

    # 2. 地上面积一致性校验：GrLivArea 与 1stFlrSF / 2ndFlrSF / LowQualFinSF 必须加得拢
    has_1st = "1stFlrSF" in explicit_non_null
    has_2nd = "2ndFlrSF" in explicit_non_null
    has_low = "LowQualFinSF" in explicit_non_null
    if "GrLivArea" in explicit_non_null:
        gr_area = normalized["GrLivArea"]
        if not has_1st and not has_2nd and not has_low:
            normalized["1stFlrSF"] = gr_area
            normalized["2ndFlrSF"] = 0.0
            normalized["LowQualFinSF"] = 0.0
        elif has_1st and not has_2nd and not has_low:
            if normalized["1stFlrSF"] > gr_area + 1e-6:
                raise ValueError(
                    f"面积特征冲突：一层面积 1stFlrSF ({normalized['1stFlrSF']:g}) "
                    f"不能大于地上总居住面积 GrLivArea ({gr_area:g})。"
                )
            normalized["2ndFlrSF"] = gr_area - normalized["1stFlrSF"]
            normalized["LowQualFinSF"] = 0.0
        elif has_2nd and not has_1st and not has_low:
            if normalized["2ndFlrSF"] > gr_area + 1e-6:
                raise ValueError(
                    f"面积特征冲突：二层面积 2ndFlrSF ({normalized['2ndFlrSF']:g}) "
                    f"不能大于地上总居住面积 GrLivArea ({gr_area:g})。"
                )
            normalized["1stFlrSF"] = gr_area - normalized["2ndFlrSF"]
            normalized["LowQualFinSF"] = 0.0
        elif has_low and not has_1st and not has_2nd:
            if normalized["LowQualFinSF"] >= gr_area:
                raise ValueError(
                    f"面积特征冲突：低质装修面积 LowQualFinSF ({normalized['LowQualFinSF']:g}) "
                    f"必须小于地上总居住面积 GrLivArea ({gr_area:g})。"
                )
            normalized["1stFlrSF"] = gr_area - normalized["LowQualFinSF"]
            normalized["2ndFlrSF"] = 0.0
        else:
            f1 = normalized.get("1stFlrSF", 0.0)
            f2 = normalized.get("2ndFlrSF", 0.0)
            fl = normalized.get("LowQualFinSF", 0.0)
            part_sum = f1 + f2 + fl
            if abs(part_sum - gr_area) > 1.0:
                raise ValueError(
                    f"面积特征冲突：1stFlrSF + 2ndFlrSF + LowQualFinSF ({part_sum:g}) "
                    f"必须等于地上总居住面积 GrLivArea ({gr_area:g})。"
                )
            normalized.setdefault("1stFlrSF", f1)
            normalized.setdefault("2ndFlrSF", f2)
            normalized.setdefault("LowQualFinSF", fl)
    elif has_1st or has_2nd or has_low:
        normalized.setdefault("1stFlrSF", float(defaults.get("1stFlrSF", 0.0)) if not has_2nd else 0.0)
        normalized.setdefault("2ndFlrSF", 0.0)
        normalized.setdefault("LowQualFinSF", 0.0)
        calc_gr = normalized["1stFlrSF"] + normalized["2ndFlrSF"] + normalized["LowQualFinSF"]
        if calc_gr <= 0:
            raise ValueError("地上居住总面积必须大于 0。")
        normalized["GrLivArea"] = calc_gr

    # 3. 车库特征逻辑冲突校验
    garage_no_signals: list[str] = []
    garage_yes_signals: list[str] = []
    if "GarageCars" in explicit_non_null:
        if normalized["GarageCars"] == 0:
            garage_no_signals.append("GarageCars=0")
        else:
            garage_yes_signals.append(f"GarageCars={normalized['GarageCars']:g}")
    if "GarageArea" in explicit_non_null:
        if normalized["GarageArea"] == 0:
            garage_no_signals.append("GarageArea=0")
        else:
            garage_yes_signals.append(f"GarageArea={normalized['GarageArea']:g}")
    if "GarageYrBlt" in explicit_non_null:
        if normalized["GarageYrBlt"] == 0:
            garage_no_signals.append("GarageYrBlt=0")
        else:
            garage_yes_signals.append(f"GarageYrBlt={normalized['GarageYrBlt']:g}")
    for g_cat in ("GarageType", "GarageFinish", "GarageQual", "GarageCond"):
        if g_cat in explicit_non_null:
            if normalized[g_cat] == "None":
                garage_no_signals.append(f"{g_cat}='None'")
            else:
                garage_yes_signals.append(f"{g_cat}={normalized[g_cat]!r}")

    if garage_no_signals and garage_yes_signals:
        raise ValueError(
            f"车库特征冲突：无车库标记 ({', '.join(garage_no_signals)}) "
            f"不能与有车库信息 ({', '.join(garage_yes_signals)}) 同时出现。"
        )
    if garage_no_signals:
        for g_num in ("GarageCars", "GarageArea", "GarageYrBlt"):
            normalized.setdefault(g_num, 0.0)
        for g_cat in ("GarageType", "GarageFinish", "GarageQual", "GarageCond"):
            normalized.setdefault(g_cat, "None")
    elif "GarageCars" in explicit_non_null and normalized["GarageCars"] > 0 and "GarageArea" not in normalized:
        normalized["GarageArea"] = float(min(max(normalized["GarageCars"] * 250.0, 200.0), 1400.0))

    # 4. 地下室特征逻辑冲突校验
    bsmt_no_signals: list[str] = []
    bsmt_yes_signals: list[str] = []
    if "TotalBsmtSF" in explicit_non_null:
        if normalized["TotalBsmtSF"] == 0:
            bsmt_no_signals.append("TotalBsmtSF=0")
        else:
            bsmt_yes_signals.append(f"TotalBsmtSF={normalized['TotalBsmtSF']:g}")
    for b_sub in ("BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF", "BsmtFullBath", "BsmtHalfBath"):
        if b_sub in explicit_non_null and normalized[b_sub] > 0:
            bsmt_yes_signals.append(f"{b_sub}={normalized[b_sub]:g}")
    for b_cat in ("BsmtQual", "BsmtCond", "BsmtFinType1"):
        if b_cat in explicit_non_null:
            if normalized[b_cat] == "None":
                bsmt_no_signals.append(f"{b_cat}='None'")
            else:
                bsmt_yes_signals.append(f"{b_cat}={normalized[b_cat]!r}")

    if bsmt_no_signals and bsmt_yes_signals:
        raise ValueError(
            f"地下室特征冲突：无地下室标记 ({', '.join(bsmt_no_signals)}) "
            f"不能与有地下室信息 ({', '.join(bsmt_yes_signals)}) 同时出现。"
        )
    if "TotalBsmtSF" in explicit_non_null and any(c in explicit_non_null for c in ("BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF")):
        bsmt_parts = (
            normalized.get("BsmtFinSF1", 0.0)
            + normalized.get("BsmtFinSF2", 0.0)
            + normalized.get("BsmtUnfSF", 0.0)
        )
        if bsmt_parts > normalized["TotalBsmtSF"] + 1.0:
            raise ValueError(
                f"地下室面积冲突：BsmtFinSF1 + BsmtFinSF2 + BsmtUnfSF ({bsmt_parts:g}) "
                f"不能大于 TotalBsmtSF ({normalized['TotalBsmtSF']:g})。"
            )
    if bsmt_no_signals:
        for b_num in ("TotalBsmtSF", "BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF", "BsmtFullBath", "BsmtHalfBath"):
            normalized.setdefault(b_num, 0.0)
        for b_cat in ("BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2"):
            normalized.setdefault(b_cat, "None")

    defaulted_count = 0
    for col in raw_feature_names:
        if col not in normalized:
            normalized[col] = defaults[col]
            defaulted_count += 1

    return normalized, defaulted_count, ignored_unknown


def predict_batch_records(
    records: list[dict[str, Any]],
    bundle: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    if bundle is None:
        bundle = get_model_bundle()

    if not isinstance(records, list) or len(records) == 0:
        raise ValueError("批量预测输入 houses 不能为空列表。")

    prepared_rows = []
    meta_per_row = []
    for idx, rec in enumerate(records):
        try:
            row, defaulted_count, ignored_unknown = _validate_and_normalize_record(rec, bundle)
        except ValueError as exc:
            raise ValueError(f"第 {idx + 1} 条样本参数错误: {exc}") from exc
        prepared_rows.append(row)
        meta_per_row.append((defaulted_count, ignored_unknown))

    raw_feature_names: list[str] = bundle["raw_feature_names"]
    numeric_cols_set = set(bundle["numeric_cols_raw"])

    df = pd.DataFrame(prepared_rows)[raw_feature_names]
    for col in raw_feature_names:
        if col in numeric_cols_set:
            df[col] = pd.to_numeric(df[col], errors="raise")
        else:
            df[col] = df[col].astype(str)

    df_fe = clean_and_engineer(
        df,
        none_cols=bundle["none_cols"],
        zero_cols=bundle["zero_cols"],
        engineered_cols=bundle["engineered_cols"],
    )

    # 三个模型并发推理，减少大批量请求耗时
    executor = get_predict_executor()
    fut_gb = executor.submit(bundle["gb_model"].predict, df_fe.copy())
    fut_lgb = executor.submit(bundle["lgb_model"].predict, df_fe.copy())
    fut_xgb = executor.submit(bundle["xgb_model"].predict, df_fe.copy())
    gb_log = fut_gb.result()
    lgb_log = fut_lgb.result()
    xgb_log = fut_xgb.result()

    weights = bundle["weights"]
    blend_log = (
        weights["gb"] * gb_log
        + weights["lgb"] * lgb_log
        + weights["xgb"] * xgb_log
    )

    gb_log_safe = np.clip(gb_log, -20.0, 20.0)
    lgb_log_safe = np.clip(lgb_log, -20.0, 20.0)
    xgb_log_safe = np.clip(xgb_log, -20.0, 20.0)
    blend_log_safe = np.clip(blend_log, -20.0, 20.0)

    gb_prices = np.expm1(gb_log_safe)
    lgb_prices = np.expm1(lgb_log_safe)
    xgb_prices = np.expm1(xgb_log_safe)
    blend_prices = np.expm1(blend_log_safe)

    results = []
    for i in range(len(records)):
        defaulted_count, ignored_unknown = meta_per_row[i]
        results.append({
            "predicted_price": round(float(blend_prices[i]), 2),
            "currency": "USD",
            "model": bundle["model_name"],
            "model_breakdown": {
                "gradient_boosting": round(float(gb_prices[i]), 2),
                "lightgbm": round(float(lgb_prices[i]), 2),
                "xgboost": round(float(xgb_prices[i]), 2),
            },
            "used_default_count": defaulted_count,
            "ignored_unknown_fields": ignored_unknown,
        })
    return results


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_model_bundle()
    get_predict_executor()
    try:
        yield
    finally:
        executor = _MODEL_STATE.get("executor")
        if executor is not None:
            executor.shutdown(wait=True)
            _MODEL_STATE["executor"] = None


app = FastAPI(
    title="House Price Prediction API",
    description="基于 GradientBoosting + LightGBM + XGBoost 融合模型的房价预测服务（支持完整 79 维特征或精简核心特征）",
    version="1.0.0",
    lifespan=lifespan,
)

# 公开接口配置：allow_origins=["*"] 时 allow_credentials 必须设为 False，避免浏览器 CORS 规范冲突
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class HouseData(BaseModel):
    features: dict[str, Any] = Field(
        ...,
        description="房屋特征字典，支持完整 79 个特征或仅传入核心特征（未传字段将使用训练集基线默认值智能补全）",
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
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
        }
    )


class BatchHouseData(BaseModel):
    houses: list[dict[str, Any]] = Field(
        ...,
        min_length=1,
        max_length=500,
        description="批量房屋特征字典列表（每次最多 500 条）",
    )


@app.get("/")
def home():
    bundle = get_model_bundle()
    return {
        "message": "House Price Prediction API is running",
        "model": bundle["model_name"],
        "docs_url": "/docs",
        "endpoints": ["GET /health", "GET /model/info", "POST /predict", "POST /predict/batch"],
    }


@app.get("/health")
def health():
    try:
        bundle = get_model_bundle()
        return {
            "status": "ok",
            "model_loaded": True,
            "model_name": bundle["model_name"],
            "raw_feature_count": len(bundle["raw_feature_names"]),
        }
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"模型未就绪: {exc}") from exc


@app.get("/model/info")
def model_info():
    bundle = get_model_bundle()
    return {
        "model_name": bundle["model_name"],
        "weights": bundle["weights"],
        "metrics": bundle["metrics"],
        "metadata": bundle["metadata"],
        "core_features": bundle["core_features"],
        "sample_request": {"features": bundle["sample_request"]},
        "raw_feature_count": len(bundle["raw_feature_names"]),
        "raw_feature_names": bundle["raw_feature_names"],
        "feature_defaults": bundle["feature_defaults"],
        "numeric_ranges": bundle["numeric_ranges"],
        "categorical_options": bundle["categorical_options"],
    }


@app.post("/predict")
async def predict(data: HouseData):
    try:
        results = await run_in_threadpool(predict_batch_records, [data.features])
        return results[0]
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"预测服务内部错误: {exc}") from exc


@app.post("/predict/batch")
async def predict_batch(data: BatchHouseData):
    try:
        results = await run_in_threadpool(predict_batch_records, data.houses)
        return {
            "count": len(results),
            "predictions": results,
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"批量预测服务内部错误: {exc}") from exc


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
