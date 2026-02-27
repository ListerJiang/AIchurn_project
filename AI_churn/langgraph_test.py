from __future__ import annotations

import os
import json
import joblib
import hashlib
from typing import TypedDict, Dict, Any, Literal, Optional, List

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, classification_report

from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI


# ============================================================
# CONFIG — update these
# ============================================================
DATA_PATH = "/Users/jiangmengjie/.cache/kagglehub/datasets/blastchar/telco-customer-churn/versions/1/WA_Fn-UseC_-Telco-Customer-Churn.csv"
DEFAULT_NEW_DATA_PATH = "new_data.csv"

ARTIFACT_DIR = "/Users/jiangmengjie/Documents/Spring2026/AI_churn/artifacts"
FEATURE_STORE_DIR = os.path.join(ARTIFACT_DIR, "feature_store")
MODEL_DIR = os.path.join(ARTIFACT_DIR, "model_registry")
LATEST_POINTER_PATH = os.path.join(MODEL_DIR, "latest_model.json")


# ============================================================
# LangGraph State
# ============================================================
class GraphState(TypedDict, total=False):
    # control
    action: Literal["train", "predict", "qa"]

    # data
    raw_df: pd.DataFrame
    customer_table: pd.DataFrame
    feature_table: pd.DataFrame
    snapshot_date: str
    feature_version: str

    # modeling
    model_version: str
    pipeline: Any
    metrics: Dict[str, Any]
    predictions: pd.DataFrame
    explanations: pd.DataFrame
    summary_for_app_agent: str

    # app
    new_data_path: str
    new_predictions: pd.DataFrame
    user_question: str
    answer: str


# ============================================================
# Helpers
# ============================================================
def _ensure_dirs():
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    os.makedirs(FEATURE_STORE_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)


def _hash_dict(d: Dict[str, Any]) -> str:
    s = json.dumps(d, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:10]


def get_llm():
    return ChatOpenAI(model="gpt-4o-mini", temperature=0)


def _save_latest_pointer(model_version: str, feature_version: str):
    _ensure_dirs()
    with open(LATEST_POINTER_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {"model_version": model_version, "feature_version": feature_version},
            f,
            ensure_ascii=False,
            indent=2,
        )


def _load_latest_pointer() -> Optional[Dict[str, str]]:
    if not os.path.exists(LATEST_POINTER_PATH):
        return None
    with open(LATEST_POINTER_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_model_from_registry(model_version: str):
    model_path = os.path.join(MODEL_DIR, f"model_{model_version}.joblib")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    return joblib.load(model_path)


def _load_model_meta(model_version: str) -> Dict[str, Any]:
    meta_path = os.path.join(MODEL_DIR, f"model_{model_version}_meta.json")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Model meta not found: {meta_path}")
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _coerce_telco_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Telco churn dataset common cleaning."""
    out = df.copy()

    if "customerID" in out.columns and "customer_id" not in out.columns:
        out = out.rename(columns={"customerID": "customer_id"})

    # TotalCharges sometimes has blanks -> coerce to numeric
    if "TotalCharges" in out.columns:
        out["TotalCharges"] = pd.to_numeric(out["TotalCharges"], errors="coerce")

    return out


def _risk_bucket(score: float) -> str:
    if score >= 0.8:
        return "high"
    if score >= 0.5:
        return "medium"
    return "low"


# ============================================================
# Agent 1 — Data layer
# ============================================================
def data_ingest_validate(state: GraphState) -> GraphState:
    _ensure_dirs()

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"DATA_PATH not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    df = _coerce_telco_columns(df)

    required_cols = {"customer_id", "Churn"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # canonical customer table (1 row per customer)
    customer_table = df.copy()

    # In real systems, snapshot_date is the "as-of" date for feature extraction (avoid leakage)
    # Here we use a constant for demonstration
    snapshot_date = "2026-02-23"

    return {
        "raw_df": df,
        "customer_table": customer_table,
        "snapshot_date": snapshot_date,
    }


def data_build_feature_tables(state: GraphState) -> GraphState:
    customer_table = state["customer_table"].copy()
    snapshot_date = state["snapshot_date"]

    # churn label
    customer_table["y"] = (customer_table["Churn"].astype(str).str.lower() == "yes").astype(int)

    # canonical feature table keyed by (customer_id, snapshot_date)
    drop_cols = ["Churn"]  # keep y
    feature_cols = [c for c in customer_table.columns if c not in drop_cols]

    feature_table = customer_table[feature_cols].copy()
    feature_table["snapshot_date"] = snapshot_date

    meta = {
        "snapshot_date": snapshot_date,
        "columns": list(feature_table.columns),
        "n_rows": int(feature_table.shape[0]),
        "data_source": "WA_Fn-UseC_-Telco-Customer-Churn.csv",
        "canonical_keys": ["customer_id", "snapshot_date"],
        "label_col": "y",
    }
    feature_version = _hash_dict(meta)

    ft_path = os.path.join(FEATURE_STORE_DIR, f"features_{feature_version}.parquet")
    feature_table.to_parquet(ft_path, index=False)

    meta_path = os.path.join(FEATURE_STORE_DIR, f"features_{feature_version}_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    return {"feature_table": feature_table, "feature_version": feature_version}


# ============================================================
# Agent 2 — Modeling/execution layer
# ============================================================
def model_train_evaluate(state: GraphState) -> GraphState:
    ft = state["feature_table"].copy()

    y = ft["y"].astype(int)
    X = ft.drop(columns=["y"])

    keys = X[["customer_id", "snapshot_date"]].copy()
    X_features = X.drop(columns=["customer_id", "snapshot_date"])

    # Drop any rows with NaN values in features to avoid issues with models
    # (e.g., LogisticRegression does not accept NaN natively).
    nan_free_mask = X_features.notna().all(axis=1)
    X_features = X_features[nan_free_mask]
    y = y[nan_free_mask]
    keys = keys[nan_free_mask]

    # detect categorical/numeric
    cat_cols = [c for c in X_features.columns if X_features[c].dtype == "object"]
    num_cols = [c for c in X_features.columns if c not in cat_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", "passthrough", num_cols),
        ],
        remainder="drop",
    )

    clf = LogisticRegression(max_iter=400)
    pipe = Pipeline(steps=[("prep", preprocessor), ("clf", clf)])

    X_train, X_test, y_train, y_test, k_train, k_test = train_test_split(
        X_features, y, keys, test_size=0.2, random_state=42, stratify=y
    )

    pipe.fit(X_train, y_train)

    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)

    metrics = {
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "accuracy": float(accuracy_score(y_test, pred)),
        "f1": float(f1_score(y_test, pred)),
        "threshold": 0.5,
        "test_size": int(len(y_test)),
        "classification_report": classification_report(y_test, pred, output_dict=True),
    }

    # Predictions table (test set)
    preds = k_test.copy()
    preds["score"] = proba
    preds["pred_label"] = pred
    preds["risk_bucket"] = preds["score"].apply(_risk_bucket)

    # Explanation table (global): coefficients on transformed features
    ohe: OneHotEncoder = pipe.named_steps["prep"].named_transformers_["cat"]
    cat_feature_names: List[str] = []
    if len(cat_cols) > 0:
        cat_feature_names = list(ohe.get_feature_names_out(cat_cols))

    feature_names = cat_feature_names + num_cols
    coef = pipe.named_steps["clf"].coef_.ravel()
    coef_df = pd.DataFrame({"feature": feature_names, "coef": coef}).sort_values("coef", ascending=False)
    explanations = coef_df.head(30).copy()

    # Model versioning + registry meta
    model_meta = {
        "feature_version": state["feature_version"],
        "snapshot_date": state["snapshot_date"],
        "algo": "logistic_regression",
        "threshold": 0.5,
        "metrics": {k: metrics[k] for k in ["roc_auc", "accuracy", "f1"]},
        # IMPORTANT: persist the expected raw feature columns (before OHE)
        "expected_feature_columns": list(X_features.columns),
        "categorical_columns": cat_cols,
        "numeric_columns": num_cols,
    }
    model_version = _hash_dict(model_meta)

    # Save artifacts
    _ensure_dirs()
    model_path = os.path.join(MODEL_DIR, f"model_{model_version}.joblib")
    joblib.dump(pipe, model_path)

    meta_path = os.path.join(MODEL_DIR, f"model_{model_version}_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(model_meta, f, ensure_ascii=False, indent=2)

    preds_path = os.path.join(MODEL_DIR, f"model_{model_version}_predictions.parquet")
    preds.to_parquet(preds_path, index=False)

    expl_path = os.path.join(MODEL_DIR, f"model_{model_version}_explanations.parquet")
    explanations.to_parquet(expl_path, index=False)

    _save_latest_pointer(model_version=model_version, feature_version=state["feature_version"])

    return {
        "pipeline": pipe,
        "model_version": model_version,
        "metrics": metrics,
        "predictions": preds,
        "explanations": explanations,
    }


def model_llm_summarize_for_app_agent(state: GraphState) -> GraphState:
    llm = get_llm()

    metrics = state["metrics"]
    explanations = state.get("explanations")
    top_drivers = []
    if explanations is not None:
        top_drivers = explanations.head(8)[["feature", "coef"]].to_dict(orient="records")

    prompt = f"""
You are the Modeling Agent handing off results to the Application Agent.

Context:
- Dataset: Telco customer churn (single-table snapshot).
- Target: y=1 if Churn == "Yes", else 0.
- Model: Logistic Regression with One-Hot Encoding for categorical variables.
- Performance:
  - ROC-AUC: {metrics.get("roc_auc")}
  - Accuracy: {metrics.get("accuracy")}
  - F1: {metrics.get("f1")}
  - Threshold: {metrics.get("threshold")}
- Top global drivers (logistic coefficients): {top_drivers}

Task:
1) Summarize model quality in plain English for a business stakeholder.
2) Explain how to interpret "score" and risk buckets (low<0.5, medium 0.5–0.8, high>=0.8).
3) Suggest 3 concrete actions a business team can take based on the outputs.
4) Provide 2 cautions/limitations (snapshot assumptions, leakage risk, missing temporal context).

Return a concise handoff message to the Application Agent (bullet points).
"""
    msg = llm.invoke(prompt)
    return {"summary_for_app_agent": msg.content}


# ============================================================
# Agent 3 — Application layer
# ============================================================
def app_predict_on_new_data(state: GraphState) -> GraphState:
    _ensure_dirs()

    # Load model/pipeline: prefer in-memory, else latest registry
    pipe = state.get("pipeline")
    model_version = state.get("model_version")

    if pipe is None:
        if not model_version:
            pointer = _load_latest_pointer()
            if not pointer:
                raise ValueError("No model available. Run training first.")
            model_version = pointer["model_version"]

        pipe = _load_model_from_registry(model_version)

    if not model_version:
        # If model_version wasn't carried, infer from latest pointer
        pointer = _load_latest_pointer()
        if pointer:
            model_version = pointer["model_version"]

    # Need expected feature columns for alignment
    if not model_version:
        raise ValueError("Missing model_version for loading model meta.")
    meta = _load_model_meta(model_version)
    expected_cols: List[str] = meta["expected_feature_columns"]

    new_path = state.get("new_data_path") or DEFAULT_NEW_DATA_PATH
    if not os.path.exists(new_path):
        raise FileNotFoundError(f"new_data_path not found: {new_path}")

    new_df = pd.read_csv(new_path)
    new_df = _coerce_telco_columns(new_df)

    if "customer_id" not in new_df.columns:
        raise ValueError("new_data.csv must contain customer_id (or customerID).")

    # Build X_features exactly as training expected (raw feature cols, before OHE)
    # 1) drop target-ish columns
    drop_if_present = ["Churn", "y", "snapshot_date"]
    x_raw = new_df.drop(columns=[c for c in drop_if_present if c in new_df.columns], errors="ignore")

    # 2) separate keys
    keys = x_raw[["customer_id"]].copy()

    # 3) align columns
    # keep only columns that the model expects; add missing with NaN
    x_feat = x_raw.drop(columns=["customer_id"], errors="ignore").copy()

    for c in expected_cols:
        if c not in x_feat.columns:
            x_feat[c] = pd.NA

    # remove any extra cols not in training
    x_feat = x_feat[expected_cols]

    scores = pipe.predict_proba(x_feat)[:, 1]

    out = keys.copy()
    out["score"] = scores
    out["risk_bucket"] = out["score"].apply(_risk_bucket)

    return {
        "pipeline": pipe,
        "model_version": model_version,
        "new_predictions": out,
    }


def app_qa_interface(state: GraphState) -> GraphState:
    llm = get_llm()
    q = (state.get("user_question") or "").strip()
    if not q:
        return {"answer": "Please provide a question."}

    model_version = state.get("model_version")
    if not model_version:
        pointer = _load_latest_pointer()
        if pointer:
            model_version = pointer["model_version"]

    metrics = state.get("metrics")
    explanations = state.get("explanations")
    summary = state.get("summary_for_app_agent", "")

    # If not provided in state, try load minimal info from disk
    meta = None
    if model_version:
        try:
            meta = _load_model_meta(model_version)
        except Exception:
            meta = None

    top_drivers = []
    if explanations is not None:
        top_drivers = explanations.head(10)[["feature", "coef"]].to_dict(orient="records")

    context = {
        "model_version": model_version,
        "metrics_available_in_state": metrics is not None,
        "metrics": {k: metrics.get(k) for k in ["roc_auc", "accuracy", "f1", "threshold"]} if metrics else None,
        "top_drivers_global": top_drivers if top_drivers else None,
        "model_meta": {
            "feature_version": meta.get("feature_version") if meta else None,
            "snapshot_date": meta.get("snapshot_date") if meta else None,
            "algo": meta.get("algo") if meta else None,
            "expected_feature_columns_count": len(meta.get("expected_feature_columns", [])) if meta else None,
        } if meta else None,
        "available_outputs": [
            "feature_store/features_<feature_version>.parquet (+meta.json)",
            "model_registry/model_<model_version>.joblib",
            "model_registry/model_<model_version>_meta.json",
            "model_registry/model_<model_version>_predictions.parquet (test-set preds)",
            "model_registry/model_<model_version>_explanations.parquet (global coefs)",
            "new_predictions(customer_id, score, risk_bucket) (when predict flow runs)",
        ],
        "handoff_summary": summary[:1500] if summary else None,
        "risk_bucket_definition": "low (<0.5), medium (0.5–0.8), high (>=0.8)",
    }

    prompt = f"""
You are the Application Agent for a churn prediction system.

You must answer user questions using ONLY the provided context.
If the user asks for information not present, explain what artifact/table would contain it and how to obtain it.

Context (JSON):
{json.dumps(context, ensure_ascii=False, indent=2)}

User question:
{q}

Answer style:
- concise
- actionable
- do not invent numbers
"""
    resp = llm.invoke(prompt)
    return {"answer": resp.content}


# ============================================================
# Routing & Graph Build
# ============================================================
def route_action(state: GraphState) -> str:
    action = state.get("action", "train")
    if action == "train":
        return "train_flow"
    if action == "predict":
        return "predict_flow"
    if action == "qa":
        return "qa_flow"
    return "train_flow"


def build_graph():
    g = StateGraph(GraphState)

    # Agent 1
    g.add_node("data_ingest_validate", data_ingest_validate)
    g.add_node("data_build_feature_tables", data_build_feature_tables)

    # Agent 2
    g.add_node("model_train_evaluate", model_train_evaluate)
    g.add_node("model_llm_summarize_for_app_agent", model_llm_summarize_for_app_agent)

    # Agent 3
    g.add_node("app_predict_on_new_data", app_predict_on_new_data)
    g.add_node("app_qa_interface", app_qa_interface)

    # entry routing
    g.set_conditional_entry_point(
        route_action,
        {
            "train_flow": "data_ingest_validate",
            "predict_flow": "app_predict_on_new_data",
            "qa_flow": "app_qa_interface",
        },
    )

    # train flow
    g.add_edge("data_ingest_validate", "data_build_feature_tables")
    g.add_edge("data_build_feature_tables", "model_train_evaluate")
    g.add_edge("model_train_evaluate", "model_llm_summarize_for_app_agent")
    g.add_edge("model_llm_summarize_for_app_agent", END)

    # predict flow
    g.add_edge("app_predict_on_new_data", END)

    # qa flow
    g.add_edge("app_qa_interface", END)

    return g.compile()


# ============================================================
# Demo Runner
# ============================================================
if __name__ == "__main__":
    """
    Examples:
    1) Train:
       python churn_langgraph.py

    2) Predict:
       (edit __main__ below or invoke graph with {"action":"predict","new_data_path":"new_data.csv"})

    3) QA:
       invoke with {"action":"qa","user_question":"..."}
    """
    app = build_graph()

    # ---------- 1) TRAIN ----------
    out = app.invoke({"action": "train"})
    print("\n=== TRAIN DONE ===")
    print("model_version:", out.get("model_version"))
    if out.get("metrics"):
        m = out["metrics"]
        print(f"ROC-AUC={m['roc_auc']:.3f} | ACC={m['accuracy']:.3f} | F1={m['f1']:.3f}")
    print("\n--- Handoff summary to App Agent ---")
    print(out.get("summary_for_app_agent", ""))

    # ---------- 2) PREDICT (optional) ----------
    if os.path.exists(DEFAULT_NEW_DATA_PATH):
        pred_out = app.invoke(
            {
                "action": "predict",
                "new_data_path": DEFAULT_NEW_DATA_PATH,
                # reuse trained model in memory for speed
                "pipeline": out.get("pipeline"),
                "model_version": out.get("model_version"),
            }
        )
        print("\n=== NEW DATA SCORED ===")
        print(pred_out["new_predictions"].head(10))

    # ---------- 3) QA (optional) ----------
    qa_out = app.invoke(
        {
            "action": "qa",
            "user_question": "How should I interpret the churn score and what actions should we take?",
            "model_version": out.get("model_version"),
            "metrics": out.get("metrics"),
            "explanations": out.get("explanations"),
            "summary_for_app_agent": out.get("summary_for_app_agent"),
        }
    )
    print("\n=== QA ===")
    print(qa_out["answer"])
