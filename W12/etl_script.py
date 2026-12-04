from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

RANDOM_SEED = 42  # 固定 seed，確保可重現
np.random.seed(RANDOM_SEED)

SOURCE = Path("credit-dirty.csv")
CLEAN_OUT = Path("credit-clean.csv")
QUARANTINE_OUT = Path("credit-quarantine.csv")
SUMMARY_OUT = Path("transformation_summary.json")

REQUIRED_COLS = ["ID", "PAY_0", "default"]


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize_signup_at_utc(val: str):
    """統一將 signup_at 轉換為 ISO-8601 UTC 時間格式 (YYYY-MM-DDTHH:MM:SSZ)，not-a-date 轉為 pd.NA。"""
    s = str(val).strip()
    if s == "" or s.lower() == "not-a-date":
        return pd.NA
    if s.endswith("Z"):
        # 網路申請：原為 ISO-8601 UTC
        ts = pd.to_datetime(s, utc=True)
    elif "+08:00" in s:
        # 分行臨櫃：台北時間 +08:00 換算為 UTC
        ts = pd.to_datetime(s).tz_convert("UTC")
    else:
        # 舊系統：MM/DD/YYYY（台北時間）先指定 Asia/Taipei 再換算為 UTC
        ts = pd.to_datetime(s, format="%m/%d/%Y").tz_localize("Asia/Taipei").tz_convert("UTC")
    return ts.strftime("%Y-%m-%dT%H:%M:%SZ")


def main():
    if not SOURCE.exists():
        raise FileNotFoundError(f"找不到來源檔案：{SOURCE}")

    # 以字串讀入並保留原始空字串，避免 pandas 自動誤判
    df = pd.read_csv(SOURCE, dtype="string", keep_default_na=False)
    missing_req = sorted(set(REQUIRED_COLS) - set(df.columns))
    if missing_req:
        raise ValueError(f"缺少必要欄位：{missing_req}")

    rows_in = len(df)
    original_columns = list(df.columns)
    df["source_row"] = range(2, rows_in + 2)

    # 步驟 1：完全相同整列去重（同一批資料重複匯出兩次，保留首筆）
    exact_dup_mask = df.duplicated(subset=original_columns, keep="first")

    # 步驟 2：隔離 ID 空白列（匯出時編號遺失，不可自行編碼以免對帳錯誤）
    blank_id_mask = df["ID"].str.strip().eq("") & ~exact_dup_mask

    # 驗證剩餘資料的 ID 是否完全唯一
    remaining_ids = df.loc[~exact_dup_mask & ~blank_id_mask, "ID"].str.strip()
    if not remaining_ids.is_unique:
        raise ValueError("發現相同 ID 但內容不同的衝突列，請先人工核對！")

    # 建立隔離清單並印出筆數與原因（不靜默丟列）
    quarantine_mask = exact_dup_mask | blank_id_mask
    quarantine = df[quarantine_mask].copy()
    quarantine["quarantine_reason"] = np.where(
        exact_dup_mask.loc[quarantine.index],
        "exact_duplicate_export",
        "blank_primary_key_ID",
    )

    clean = df[~quarantine_mask].copy()
    assert rows_in == len(clean) + len(quarantine), "列數守恆檢核失敗！"

    # 步驟 3：逐欄清洗與型別／格式轉換（保留全部原始 8 欄，不刪欄）
    # 3-1. ID：保留原始編號，僅去除前後空白
    clean["ID"] = clean["ID"].str.strip()

    # 3-2. AGE：-1（舊系統預設值）、unknown（辨識失敗）、空白（漏填）均轉為 pd.NA，型別轉為可空整數 Int64
    clean["AGE"] = pd.to_numeric(
        clean["AGE"].str.strip().replace({"-1": pd.NA, "unknown": pd.NA, "": pd.NA}),
        errors="coerce",
    ).astype("Int64")

    # 3-3. MARITAL_STATUS：?? 與 NULL（拒答）統一為 pd.NA（保留欄位但不納入模型特徵）
    clean["MARITAL_STATUS"] = (
        clean["MARITAL_STATUS"].str.strip().replace({"??": pd.NA, "NULL": pd.NA, "": pd.NA})
    )

    # 3-4. PAY_0：保留 -2, -1, 0, 1, 2 數值；'late'（已逾期但未知月數）轉為 pd.NA，避免誤補成 1 稀釋嚴重度
    clean["PAY_0"] = pd.to_numeric(
        clean["PAY_0"].str.strip().replace({"late": pd.NA, "": pd.NA}),
        errors="coerce",
    ).astype("Int64")

    # 3-5. BILL_AMT1：空白（尚未出帳）與 n/a（帳務同步失敗）均轉為標準數值缺值 Float64
    clean["BILL_AMT1"] = pd.to_numeric(
        clean["BILL_AMT1"].str.strip().replace({"": pd.NA, "n/a": pd.NA}),
        errors="coerce",
    ).astype("Float64")

    # 3-6. default：目標變數，驗證僅含 0 與 1 並轉為整數
    clean["default"] = pd.to_numeric(clean["default"].str.strip(), errors="raise").astype("int64")
    if not clean["default"].isin([0, 1]).all():
        raise ValueError("default 欄位包含 0/1 以外的非法值！")

    # 3-7. signup_at：統一轉換為 ISO-8601 UTC 時間格式 (YYYY-MM-DDTHH:MM:SSZ)，not-a-date 轉為 pd.NA
    clean["signup_at"] = clean["signup_at"].apply(normalize_signup_at_utc)

    # 3-8. LEAK_FUTURE_DEFAULT：事後催收註記（資料洩漏欄位），轉為整數保留欄位（嚴禁納入訓練特徵）
    clean["LEAK_FUTURE_DEFAULT"] = pd.to_numeric(
        clean["LEAK_FUTURE_DEFAULT"].str.strip(), errors="raise"
    ).astype("int64")

    # 輸出至 credit-clean.csv（保留全部 8 個原始欄位）
    clean_final = clean[original_columns].copy()
    clean_final.to_csv(CLEAN_OUT, index=False)
    quarantine.to_csv(QUARANTINE_OUT, index=False)

    # 計算 QA 定義之 missing_rate（ID, PAY_0, default 任一欄缺值列數 / 總列數）
    qa_missing_rows = int(
        (clean_final["ID"].isna() | clean_final["PAY_0"].isna() | clean_final["default"].isna()).sum()
    )
    qa_missing_rate = qa_missing_rows / len(clean_final)

    summary = {
        "random_seed": RANDOM_SEED,
        "source_file": str(SOURCE),
        "source_sha256": file_sha256(SOURCE),
        "output_file": str(CLEAN_OUT),
        "output_sha256": file_sha256(CLEAN_OUT),
        "rows_in": rows_in,
        "rows_out": len(clean_final),
        "quarantined_total": len(quarantine),
        "quarantined_breakdown": {
            "exact_duplicate_export": int(exact_dup_mask.sum()),
            "blank_primary_key_ID": int(blank_id_mask.sum()),
        },
        "qa_missing_rows_ID_PAY0_default": qa_missing_rows,
        "qa_missing_rate_pct": round(qa_missing_rate * 100, 2),
    }
    SUMMARY_OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== 資料清洗完成摘要 ===")
    print(f"處理前總列數：{rows_in}")
    print(f"隔離／排除總列數：{len(quarantine)}（完全重複匯出：{int(exact_dup_mask.sum())} 筆；ID 空白隔離：{int(blank_id_mask.sum())} 筆）")
    print(f"處理後總列數：{len(clean_final)}")
    print(f"QA 缺漏率 (ID, PAY_0, default 任一缺值)：{qa_missing_rows} / {len(clean_final)} = {qa_missing_rate:.2%}（門檻 < 20%）")


if __name__ == "__main__":
    main()