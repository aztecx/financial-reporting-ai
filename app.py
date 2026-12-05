"""Streamlit front-end: Chinese financial report scoring with a local Ollama model."""
import io
import json
import time

import pandas as pd
import streamlit as st

import batch_processor as bp
import ollama_client as oc
import report_parser as rp

st.set_page_config(page_title="Boyang Experinment Playground for Financial Report AI", page_icon="", layout="wide")

DEFAULT_SYSTEM = "你是一位资深的中国A股证券分析师和会计学研究专家，擅长基于上市公司年度报告进行客观、严谨的投资价值评估。只依据报告内容作答，不要编造数据。"
DEFAULT_RUBRIC = """请阅读下面的上市公司财务报告，并按以下维度进行评分（0-100分，分数越高越好）：
1. profitability（盈利能力）：营业收入、净利润、毛利率、ROE 及其变化趋势。
2. financial_health（财务健康）：资产负债率、流动性、现金流质量、债务风险。
3. governance_risk（治理与风险）：审计意见、内部控制、关联交易、诉讼与处罚、大股东质押等（风险越低分数越高）。
4. growth（成长性）：收入与利润增速、研发投入、行业前景、战略布局。
overall_score 为综合评分（0-100）。同时提取 company_name（公司名称）、stock_code（6位股票代码），
列出 key_strengths（主要优势）与 risk_flags（风险提示），并在 reasoning_summary 中用简明中文说明评分理由。"""

PREPROC_MODES = ["Full Text (truncated to max chars)", "Smart Financial Section Extractor"]


def ss(key, default):
    return st.session_state.setdefault(key, default)


# ───────────────────────── Sidebar ─────────────────────────
with st.sidebar:
    st.title("⚙️ Controls")
    st.caption("Ollama: " + oc.BASE_URL)
    ok, msg = oc.check_connection()
    models = oc.list_models() if ok else []
    if not ok:
        st.warning("⏳ Ollama is still starting up… please wait a minute and refresh the page.")
    elif not models:
        st.info(f"⏳ First launch: the default model **{oc.DEFAULT_MODEL}** is still downloading "
                "(this can take several minutes). Refresh this page in a bit.")
    elif not oc.model_installed(oc.DEFAULT_MODEL, models):
        st.success("🟢 Connected to Ollama")
        st.info(f"Default model **{oc.DEFAULT_MODEL}** is not installed yet (maybe still downloading). "
                "You can use another installed model meanwhile.")
    else:
        st.success("🟢 Connected to Ollama — ready")

    options = models or [oc.DEFAULT_MODEL]
    idx = options.index(oc.DEFAULT_MODEL) if oc.DEFAULT_MODEL in options else (
        options.index(oc.DEFAULT_MODEL + ":latest") if oc.DEFAULT_MODEL + ":latest" in options else 0)
    model = st.selectbox("Active model", options, index=idx)

    with st.expander("⬇️ Download a new model"):
        new_model = st.text_input("Model name", placeholder="qwen3.5:9b, qwen2.5:14b, qwen3.8:27b")
        if st.button("Download Model", disabled=not ok):
            if new_model.strip():
                bar, txt = st.progress(0.0), st.empty()
                try:
                    for status, frac in oc.pull_model(new_model.strip()):
                        txt.text(status)
                        if frac is not None:
                            bar.progress(frac)
                    bar.progress(1.0)
                    st.success("Done! Refreshing…")
                    time.sleep(1)
                    st.rerun()
                except Exception as e:  # noqa: BLE001
                    st.error(f"Download failed: {e}")

    st.subheader("🔬 Reproducibility")
    temperature = st.slider("Temperature", 0.0, 1.0, 0.0, 0.05,
                            help="0.0 = deterministic scoring (recommended for research).")
    seed = st.number_input("Random seed", value=42, step=1)
    num_ctx = st.select_slider("Context window (num_ctx)", [4096, 8192, 16384, 32768, 65536], value=16384,
                               help="Larger = reads more text but uses much more RAM/VRAM.")

    st.subheader("📄 Report pre-processor")
    mode = st.radio("Mode", PREPROC_MODES,
                    help="The smart extractor keeps 董事会报告, 管理层讨论与分析, 审计报告, 重要事项, 财务报表.")
    max_chars = st.number_input("Max characters sent to model", 2000, 200000, 30000, 1000,
                                help="Roughly 1 Chinese character ≈ 1–1.5 tokens. Keep it below num_ctx.")
    if max_chars * 1.5 > num_ctx:
        st.caption("⚠️ Max characters may exceed the context window; consider raising num_ctx.")

st.title("Boyang Experinment Playground for Financial Report AI")
tab1, tab2, tab3 = st.tabs(["🧪 Single Report Lab", "🏭 Batch Processing", "🏆 Results Explorer"])

# ───────────────────────── Tab 1 ─────────────────────────
with tab1:
    ss("system_prompt", DEFAULT_SYSTEM)
    ss("rubric_prompt", DEFAULT_RUBRIC)

    saved = bp.list_rubrics()
    c1, c2 = st.columns([3, 1])
    load_name = c1.selectbox("Load saved rubric preset", ["—"] + saved, key="lab_load")
    if c2.button("Load", key="lab_load_btn") and load_name != "—":
        r = bp.load_rubric(load_name)
        st.session_state.system_prompt = r["system_prompt"]
        st.session_state.rubric_prompt = r["rubric_prompt"]
        st.rerun()

    st.text_area("System Role", key="system_prompt", height=100)
    st.text_area("Scoring Prompt / Rubric", key="rubric_prompt", height=260)

    s1, s2 = st.columns([3, 1])
    preset_name = s1.text_input("Save as preset name", placeholder="stage1_general", key="preset_name")
    if s2.button("Save Rubric Preset"):
        if preset_name.strip():
            saved_as = bp.save_rubric(preset_name, st.session_state.system_prompt, st.session_state.rubric_prompt)
            st.success(f"Saved to data/rubrics/{saved_as}.json")
        else:
            st.warning("Type a preset name first.")

    up = st.file_uploader("Drop a .txt report here", type=["txt"])
    if up is not None:
        text, enc = rp.decode_bytes(up.getvalue())
        st.caption(f"Detected encoding: **{enc}** · {len(text):,} characters")
        processed, info = rp.preprocess(text, mode, int(max_chars))
        st.caption(info)
        with st.expander("Preview of text sent to the model"):
            st.text(processed[:5000] + ("…" if len(processed) > 5000 else ""))

        if st.button("▶️ Score this report", type="primary", disabled=not models):
            with st.spinner("Model is reading the report…"):
                t0 = time.time()
                try:
                    res = oc.score_report(processed, st.session_state.system_prompt,
                                          st.session_state.rubric_prompt, model, temperature, seed, num_ctx)
                    st.session_state.lab_result = (res, time.time() - t0)
                except Exception as e:  # noqa: BLE001
                    st.session_state.pop("lab_result", None)
                    st.error(f"Scoring failed: {e}")

    if "lab_result" in st.session_state:
        res, secs = st.session_state.lab_result
        st.subheader(f"{res['company_name']} ({res['stock_code']})  ·  {secs:.1f}s")
        cols = st.columns(5)
        cols[0].metric("Overall", res["overall_score"])
        for col, (k, v) in zip(cols[1:], res["sub_scores"].items()):
            col.metric(k.replace("_", " ").title(), v)
        a, b = st.columns(2)
        a.markdown("**Key strengths**\n\n" + "\n".join(f"- {x}" for x in res["key_strengths"]))
        b.markdown("**Risk flags**\n\n" + "\n".join(f"- {x}" for x in res["risk_flags"]))
        st.markdown("**Reasoning**\n\n" + res["reasoning_summary"])
        with st.expander("Raw JSON"):
            st.json(res)

# ───────────────────────── Tab 2 ─────────────────────────
with tab2:
    files = bp.scan_reports()
    st.metric("`.txt` reports found in data/input_reports", len(files))
    if not files:
        st.info("Copy your .txt files (sub-folders are fine) into the `data/input_reports` folder, then refresh.")

    presets = bp.list_rubrics()
    b1, b2 = st.columns(2)
    preset = b1.selectbox("Rubric preset", ["(Default Chinese A-share prompt)"] + presets, key="batch_preset")
    out_name = b2.text_input("Output filename", "stage2_scores.csv")

    if preset in presets:
        r = bp.load_rubric(preset)
        sys_p, rub_p = r["system_prompt"], r["rubric_prompt"]
    else:
        sys_p, rub_p = DEFAULT_SYSTEM, DEFAULT_RUBRIC

    csv_path = bp.OUTPUT_DIR / bp.safe_name(out_name)
    already = bp.done_files(csv_path)
    if already:
        st.info(f"Resuming: {len(already)} reports already recorded in {csv_path.name} will be skipped.")

    st.caption("To stop: press the Stop button (top right) or close the browser tab. "
               "Progress is saved after every report; click Start / Resume to continue.")

    if st.button("🚀 Start / Resume Batch", type="primary", disabled=not (files and models)):
        bar = st.progress(0.0)
        stats = st.empty()
        errbox = st.empty()
        table = st.empty()
        recent = []
        for p in bp.run_batch(files, out_name, sys_p, rub_p, model, temperature, seed,
                              num_ctx, mode, int(max_chars)):
            bar.progress(p["processed"] / max(1, p["total"]))
            eta = f"{p['eta'] / 60:.1f} min" if p["eta"] is not None else "–"
            stats.markdown(
                f"**Processed {p['processed']} / {p['total']}** · elapsed {p['elapsed'] / 60:.1f} min · "
                f"avg {p['avg']:.1f} s/report · remaining ≈ {eta} · errors {p['errors']}")
            if p.get("last_error"):
                errbox.warning(f"Failed: {p['last_error'][0]} — {p['last_error'][1][:200]} "
                               "(logged; will be retried on next resume)")
            if p["last_row"]:
                recent.append(p["last_row"])
                table.dataframe(pd.DataFrame(recent[-10:][::-1])[
                    ["company_name", "stock_code", "overall_score", "profitability", "financial_health",
                     "governance_risk", "growth", "seconds"]], use_container_width=True)
        st.success("Batch finished.")

    if csv_path.exists():
        df = pd.read_csv(csv_path, encoding="utf-8-sig", dtype={"stock_code": str})
        st.subheader(f"{csv_path.name} — {len(df)} rows")
        d1, d2, _ = st.columns([1, 1, 3])
        d1.download_button("⬇️ CSV", csv_path.read_bytes(), file_name=csv_path.name, mime="text/csv")
        buf = io.BytesIO()
        df.to_excel(buf, index=False)
        d2.download_button("⬇️ Excel (.xlsx)", buf.getvalue(), file_name=csv_path.stem + ".xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

# ───────────────────────── Tab 3 ─────────────────────────
with tab3:
    csvs = bp.list_result_csvs()
    if not csvs:
        st.info("No result files yet. Run a batch first.")
    else:
        pick = st.selectbox("Result file", csvs)
        df = pd.read_csv(bp.OUTPUT_DIR / pick, encoding="utf-8-sig", dtype={"stock_code": str}).fillna("")
        f1, f2, f3 = st.columns(3)
        code_q = f1.text_input("Filter by stock code / company name")
        lo, hi = f2.slider("Overall score range", 0, 100, (0, 100))
        sort_col = f3.selectbox("Sort by", ["overall_score", "profitability", "financial_health",
                                            "governance_risk", "growth", "stock_code"])
        asc = st.checkbox("Ascending", False)
        view = df[(df["overall_score"].astype(float) >= lo) & (df["overall_score"].astype(float) <= hi)]
        if code_q:
            m = view["stock_code"].astype(str).str.contains(code_q, case=False) | \
                view["company_name"].astype(str).str.contains(code_q, case=False)
            view = view[m]
        view = view.sort_values(sort_col, ascending=asc)
        st.caption(f"{len(view)} of {len(df)} companies")
        st.dataframe(view.drop(columns=["reasoning_summary", "key_strengths", "risk_flags"], errors="ignore"),
                     use_container_width=True, hide_index=True)

        if len(view):
            labels = (view["stock_code"].astype(str) + " " + view["company_name"].astype(str)
                      + "  (" + view["overall_score"].astype(str) + ")").tolist()
            sel = st.selectbox("Company details", labels)
            row = view.iloc[labels.index(sel)]
            with st.expander("Details", expanded=True):
                st.markdown(f"**File:** `{row['file']}`")
                st.markdown("**Reasoning**\n\n" + str(row["reasoning_summary"]))
                st.markdown("**Key strengths**\n\n" + "\n".join(f"- {x}" for x in str(row["key_strengths"]).split(" | ") if x))
                st.markdown("**Risk flags**\n\n" + "\n".join(f"- {x}" for x in str(row["risk_flags"]).split(" | ") if x))
