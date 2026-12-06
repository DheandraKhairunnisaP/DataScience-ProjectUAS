import json
import re
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
PREPROCESSOR_DIR = BASE_DIR / "data" / "processed_data"
MODEL_DIR = BASE_DIR / "models"
EVAL_DIR = BASE_DIR / "docs" / "eval_results"

DATASET_CONFIGS = {
    1: {
        "id": 1,
        "code": "Skala Makro",
        "title": "Makro Nasional",
        "model_name": "XGBoost (Tuned)",
        "model_family": "Advanced ML",
        "test_r2": 0.9799,
        "test_rmse": 1.2390,
        "test_mae": 0.6319,
        "latency_ms_1k": 15.388,
        "preprocessor_file": "dataset_1_preprocessor.pkl",
        "model_file": "xgb_tuned_dataset_1.pkl",
        "crop_col": "Item",
        "rain_col": "average_rain_fall_mm_per_year",
        "temp_col": "avg_temp",
        "fields": [
            {"name": "Item", "label": "Komoditas", "type": "select", "group": "core"},
            {"name": "average_rain_fall_mm_per_year", "label": "Curah Hujan (mm/thn)", "type": "number", "min": 10.0, "max": 5000.0, "step": 10.0, "default": 1083.0, "group": "core"},
            {"name": "avg_temp", "label": "Suhu (°C)", "type": "number", "min": -5.0, "max": 45.0, "step": 0.1, "default": 21.5, "group": "core"},
            {"name": "Area", "label": "Negara", "type": "select", "group": "detail"},
            {"name": "Year", "label": "Tahun", "type": "number", "min": 1990, "max": 2035, "step": 1, "default": 2010, "group": "detail"},
            {"name": "pesticides_tonnes", "label": "Pestisida (ton)", "type": "number", "min": 0.0, "max": 500000.0, "step": 100.0, "default": 17529.0, "group": "detail"},
        ],
        "presets": {
            "normal": {
                "label": "Normal",
                "values": {
                    "Area": "Indonesia",
                    "Item": "Rice, paddy",
                    "Year": 2012,
                    "average_rain_fall_mm_per_year": 2702.0,
                    "pesticides_tonnes": 1597.0,
                    "avg_temp": 26.8,
                },
            },
            "drought": {
                "label": "Kekeringan",
                "values": {
                    "Area": "Indonesia",
                    "Item": "Rice, paddy",
                    "Year": 2012,
                    "average_rain_fall_mm_per_year": 950.0,
                    "pesticides_tonnes": 1597.0,
                    "avg_temp": 29.8,
                },
            },
            "heatwave": {
                "label": "Suhu Ekstrem",
                "values": {
                    "Area": "India",
                    "Item": "Wheat",
                    "Year": 2012,
                    "average_rain_fall_mm_per_year": 620.0,
                    "pesticides_tonnes": 42000.0,
                    "avg_temp": 31.5,
                },
            },
        },
    },
    2: {
        "id": 2,
        "code": "Manajemen Lahan",
        "title": "Lahan Regional",
        "model_name": "Ridge (Tuned)",
        "model_family": "Baseline ML",
        "test_r2": 0.9128,
        "test_rmse": 0.5005,
        "test_mae": 0.3994,
        "latency_ms_1k": 0.070,
        "preprocessor_file": "dataset_2_preprocessor.pkl",
        "model_file": "tuned_baseline_dataset_2.pkl",
        "crop_col": "Crop",
        "rain_col": "Rainfall_mm",
        "temp_col": "Temperature_Celsius",
        "fields": [
            {"name": "Crop", "label": "Komoditas", "type": "select", "group": "core"},
            {"name": "Rainfall_mm", "label": "Curah Hujan (mm)", "type": "number", "min": 50.0, "max": 1500.0, "step": 5.0, "default": 550.0, "group": "core"},
            {"name": "Temperature_Celsius", "label": "Suhu (°C)", "type": "number", "min": 5.0, "max": 48.0, "step": 0.5, "default": 27.5, "group": "core"},
            {"name": "Region", "label": "Wilayah", "type": "select", "group": "detail"},
            {"name": "Soil_Type", "label": "Jenis Tanah", "type": "select", "group": "detail"},
            {"name": "Weather_Condition", "label": "Cuaca", "type": "select", "group": "detail"},
            {"name": "Fertilizer_Used", "label": "Pemupukan", "type": "boolean", "default": True, "group": "detail"},
            {"name": "Irrigation_Used", "label": "Irigasi", "type": "boolean", "default": True, "group": "detail"},
            {"name": "Days_to_Harvest", "label": "Hari Panen", "type": "number", "min": 45, "max": 180, "step": 1, "default": 105, "group": "detail"},
        ],
        "presets": {
            "normal": {
                "label": "Normal",
                "values": {
                    "Region": "South",
                    "Soil_Type": "Loam",
                    "Crop": "Rice",
                    "Weather_Condition": "Rainy",
                    "Fertilizer_Used": True,
                    "Irrigation_Used": True,
                    "Rainfall_mm": 680.0,
                    "Temperature_Celsius": 26.5,
                    "Days_to_Harvest": 110,
                },
            },
            "drought": {
                "label": "Kekeringan",
                "values": {
                    "Region": "South",
                    "Soil_Type": "Loam",
                    "Crop": "Rice",
                    "Weather_Condition": "Sunny",
                    "Fertilizer_Used": True,
                    "Irrigation_Used": False,
                    "Rainfall_mm": 160.0,
                    "Temperature_Celsius": 35.5,
                    "Days_to_Harvest": 110,
                },
            },
            "heatwave": {
                "label": "Suhu Ekstrem",
                "values": {
                    "Region": "West",
                    "Soil_Type": "Sandy",
                    "Crop": "Maize",
                    "Weather_Condition": "Sunny",
                    "Fertilizer_Used": False,
                    "Irrigation_Used": False,
                    "Rainfall_mm": 190.0,
                    "Temperature_Celsius": 38.5,
                    "Days_to_Harvest": 95,
                },
            },
        },
    },
    3: {
        "id": 3,
        "code": "Sensor Tanah",
        "title": "Plot Presisi",
        "model_name": "Ridge (Tuned)",
        "model_family": "Baseline ML",
        "test_r2": 0.9826,
        "test_rmse": 5.0142,
        "test_mae": 4.0359,
        "latency_ms_1k": 0.249,
        "preprocessor_file": "dataset_3_preprocessor.pkl",
        "model_file": "tuned_baseline_dataset_3.pkl",
        "crop_col": "Crop",
        "rain_col": "Rainfall_mm",
        "temp_col": "Temperature_C",
        "fields": [
            {"name": "Crop", "label": "Komoditas", "type": "select", "group": "core"},
            {"name": "Rainfall_mm", "label": "Curah Hujan (mm)", "type": "number", "min": 50.0, "max": 2000.0, "step": 10.0, "default": 845.0, "group": "core"},
            {"name": "Temperature_C", "label": "Suhu (°C)", "type": "number", "min": 5.0, "max": 45.0, "step": 0.5, "default": 25.0, "group": "core"},
            {"name": "Region", "label": "Zona Lahan", "type": "select", "group": "detail"},
            {"name": "Soil_Type", "label": "Tipe Tanah", "type": "select", "group": "detail"},
            {"name": "Soil_pH", "label": "pH Tanah", "type": "number", "min": 4.0, "max": 9.0, "step": 0.1, "default": 6.5, "group": "detail"},
            {"name": "Humidity_pct", "label": "Kelembapan (%)", "type": "number", "min": 10.0, "max": 100.0, "step": 1.0, "default": 60.0, "group": "detail"},
            {"name": "Irrigation", "label": "Irigasi", "type": "select", "group": "detail"},
            {"name": "Fertilizer_Used_kg", "label": "Pupuk (kg/ha)", "type": "number", "min": 0.0, "max": 500.0, "step": 5.0, "default": 175.0, "group": "detail"},
            {"name": "Pesticides_Used_kg", "label": "Pestisida (kg/ha)", "type": "number", "min": 0.0, "max": 100.0, "step": 1.0, "default": 25.0, "group": "detail"},
            {"name": "Planting_Density", "label": "Kepadatan (/m²)", "type": "number", "min": 1.0, "max": 40.0, "step": 0.5, "default": 15.0, "group": "detail"},
            {"name": "Previous_Crop", "label": "Tanaman Sebelumnya", "type": "select", "group": "detail"},
        ],
        "presets": {
            "normal": {
                "label": "Normal",
                "values": {
                    "Crop": "Rice",
                    "Region": "Region_A",
                    "Soil_Type": "Loam",
                    "Irrigation": "Drip",
                    "Previous_Crop": "Maize",
                    "Soil_pH": 6.5,
                    "Rainfall_mm": 920.0,
                    "Temperature_C": 25.0,
                    "Humidity_pct": 68.0,
                    "Fertilizer_Used_kg": 210.0,
                    "Pesticides_Used_kg": 20.0,
                    "Planting_Density": 18.0,
                },
            },
            "drought": {
                "label": "Kekeringan",
                "values": {
                    "Crop": "Rice",
                    "Region": "Region_A",
                    "Soil_Type": "Sandy",
                    "Irrigation": "Flood",
                    "Previous_Crop": "Maize",
                    "Soil_pH": 5.8,
                    "Rainfall_mm": 260.0,
                    "Temperature_C": 33.5,
                    "Humidity_pct": 34.0,
                    "Fertilizer_Used_kg": 120.0,
                    "Pesticides_Used_kg": 20.0,
                    "Planting_Density": 14.0,
                },
            },
            "heatwave": {
                "label": "Suhu Ekstrem",
                "values": {
                    "Crop": "Wheat",
                    "Region": "Region_C",
                    "Soil_Type": "Clay",
                    "Irrigation": "Sprinkler",
                    "Previous_Crop": "Barley",
                    "Soil_pH": 7.1,
                    "Rainfall_mm": 310.0,
                    "Temperature_C": 34.5,
                    "Humidity_pct": 32.0,
                    "Fertilizer_Used_kg": 150.0,
                    "Pesticides_Used_kg": 30.0,
                    "Planting_Density": 15.0,
                },
            },
        },
    },
}


class ModelRegistry:
    def __init__(self):
        self.preprocessors = {}
        self.models = {}
        self.categories = {}
        self.prediction_offsets = {}
        self._load_all()

    def _detect_xgb_base_score_offset(self, model, model_path: Path) -> float:
        if not hasattr(model, "get_booster"):
            return 0.0
        try:
            cfg = json.loads(model.get_booster().save_config())
            loaded_raw = str(cfg["learner"]["learner_model_param"]["base_score"]).strip("[]")
            loaded_base = float(loaded_raw)
        except Exception:
            return 0.0

        try:
            raw_bytes = model_path.read_bytes()
            match = re.search(rb"base_score.{0,20}\[([0-9eE.+\-]+)\]", raw_bytes)
            if match:
                serialized_base = float(match.group(1).decode("ascii"))
                if abs(serialized_base - loaded_base) > 1e-4:
                    return serialized_base - loaded_base
        except Exception:
            return 0.0
        return 0.0

    def _extract_categories(self, preprocessor):
        extracted = {}
        for name, transformer, cols in getattr(preprocessor, "transformers_", []):
            if name == "remainder":
                continue
            steps = [s for _, s in transformer.named_steps.items()] if hasattr(transformer, "named_steps") else [transformer]
            for step in steps:
                if hasattr(step, "categories_"):
                    for col, cats in zip(cols, step.categories_):
                        extracted[col] = [c.item() if hasattr(c, "item") else c for c in cats]
        return extracted

    def _load_all(self):
        for ds_id, cfg in DATASET_CONFIGS.items():
            prep_path = PREPROCESSOR_DIR / cfg["preprocessor_file"]
            model_path = MODEL_DIR / cfg["model_file"]
            preprocessor = joblib.load(prep_path)
            model = joblib.load(model_path)
            self.preprocessors[ds_id] = preprocessor
            self.models[ds_id] = model
            self.categories[ds_id] = self._extract_categories(preprocessor)
            self.prediction_offsets[ds_id] = self._detect_xgb_base_score_offset(model, model_path)

    def _predict_array(self, ds_id: int, X_proc) -> np.ndarray:
        raw_preds = np.asarray(self.models[ds_id].predict(X_proc), dtype=float)
        corrected = raw_preds + self.prediction_offsets.get(ds_id, 0.0)
        return np.maximum(0.0, corrected)

    def detect_dataset_from_columns(self, columns: list[str]) -> int:
        col_set = set(columns)
        best_match = None
        best_missing = None

        for ds_id in [3, 2, 1]:
            req_cols = {f["name"] for f in DATASET_CONFIGS[ds_id]["fields"]}
            missing = sorted(req_cols - col_set)
            if not missing:
                return ds_id
            if best_missing is None or len(missing) < len(best_missing):
                best_match = ds_id
                best_missing = missing

        raise ValueError(
            f"Skema CSV tidak cocok. Paling mendekati {DATASET_CONFIGS[best_match]['title']}, kurang kolom: {', '.join(best_missing)}"
        )

    def get_schemas(self):
        schemas = {}
        for ds_id, cfg in DATASET_CONFIGS.items():
            cats = self.categories.get(ds_id, {})
            fields = []
            for f in cfg["fields"]:
                item = dict(f)
                if f["type"] == "select":
                    options = cats.get(f["name"], [])
                    item["options"] = options
                    if options:
                        default_preset = cfg["presets"]["normal"]["values"].get(f["name"])
                        item["default"] = default_preset if default_preset in options else options[0]
                fields.append(item)
            schemas[str(ds_id)] = {
                "id": cfg["id"],
                "code": cfg["code"],
                "title": cfg["title"],
                "model_name": cfg["model_name"],
                "model_family": cfg["model_family"],
                "test_r2": cfg["test_r2"],
                "test_rmse": cfg["test_rmse"],
                "test_mae": cfg["test_mae"],
                "latency_ms_1k": cfg["latency_ms_1k"],
                "crop_col": cfg["crop_col"],
                "rain_col": cfg["rain_col"],
                "temp_col": cfg["temp_col"],
                "fields": fields,
                "presets": cfg["presets"],
            }
        return schemas

    def _prepare_dataframe(self, ds_id: int, rows: list[dict]) -> pd.DataFrame:
        cfg = DATASET_CONFIGS[ds_id]
        preprocessor = self.preprocessors[ds_id]
        df = pd.DataFrame(rows)

        for field in cfg["fields"]:
            col = field["name"]
            if col not in df.columns:
                raise ValueError(f"Kolom wajib tidak ditemukan: {col}")
            if field["type"] == "number":
                df[col] = pd.to_numeric(df[col], errors="raise")
            elif field["type"] == "boolean":
                df[col] = df[col].apply(
                    lambda v: v if isinstance(v, bool) else str(v).strip().lower() in {"true", "1", "yes", "ya"}
                )

        rain_col = cfg["rain_col"]
        temp_col = cfg["temp_col"]
        df["Rainfall_Temp_Interaction"] = df[rain_col] * df[temp_col]

        expected_cols = list(getattr(preprocessor, "feature_names_in_", [f["name"] for f in cfg["fields"]] + ["Rainfall_Temp_Interaction"]))
        return df[expected_cols]

    def predict_single(self, ds_id: int, features: dict) -> dict:
        if ds_id not in DATASET_CONFIGS:
            raise ValueError(f"Dataset ID tidak valid: {ds_id}")

        cfg = DATASET_CONFIGS[ds_id]
        t0 = time.perf_counter()
        df_input = self._prepare_dataframe(ds_id, [features])
        X_proc = self.preprocessors[ds_id].transform(df_input)
        pred_value = float(self._predict_array(ds_id, X_proc)[0])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        normal_features = dict(cfg["presets"]["normal"]["values"])
        for f in cfg["fields"]:
            if f["type"] in {"select", "boolean"} and f["name"] in features:
                normal_features[f["name"]] = features[f["name"]]

        df_baseline = self._prepare_dataframe(ds_id, [normal_features])
        X_base_proc = self.preprocessors[ds_id].transform(df_baseline)
        baseline_value = float(self._predict_array(ds_id, X_base_proc)[0])

        delta_pct = ((pred_value - baseline_value) / abs(baseline_value) * 100.0) if baseline_value != 0 else 0.0

        return {
            "dataset": ds_id,
            "route_title": cfg["title"],
            "model_name": cfg["model_name"],
            "test_r2": cfg["test_r2"],
            "test_rmse": cfg["test_rmse"],
            "predicted_yield_tons_per_ha": round(pred_value, 4),
            "baseline_yield_tons_per_ha": round(baseline_value, 4),
            "delta_pct": round(delta_pct, 2),
            "interaction_value": round(float(df_input["Rainfall_Temp_Interaction"].iloc[0]), 2),
            "inference_ms": round(elapsed_ms, 3),
        }

    def predict_batch_df(self, ds_id: int | None, raw_df: pd.DataFrame) -> tuple[int, pd.DataFrame]:
        resolved_id = ds_id if ds_id in DATASET_CONFIGS else self.detect_dataset_from_columns(list(raw_df.columns))
        records = raw_df.to_dict(orient="records")
        df_prepared = self._prepare_dataframe(resolved_id, records)
        X_proc = self.preprocessors[resolved_id].transform(df_prepared)
        preds = self._predict_array(resolved_id, X_proc)
        result_df = raw_df.copy()
        result_df["Rainfall_Temp_Interaction"] = df_prepared["Rainfall_Temp_Interaction"].values
        result_df["Predicted_Yield_tons_per_ha"] = [round(float(x), 4) for x in preds]
        return resolved_id, result_df

    def get_sample_csv_df(self, ds_id: int) -> pd.DataFrame:
        cfg = DATASET_CONFIGS[ds_id]
        rows = [preset["values"] for preset in cfg["presets"].values()]
        return pd.DataFrame(rows)

    def get_evaluation_tables(self) -> dict:
        all_models_path = EVAL_DIR / "test_set_evaluation_9_models.csv"
        best_models_path = EVAL_DIR / "test_set_best_models_summary.csv"
        all_models = pd.read_csv(all_models_path).to_dict(orient="records") if all_models_path.exists() else []
        best_models = pd.read_csv(best_models_path).to_dict(orient="records") if best_models_path.exists() else []
        return {"all_models": all_models, "best_models": best_models}
