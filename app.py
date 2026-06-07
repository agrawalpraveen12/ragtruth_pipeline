"""
app.py — HalluRAG Streamlit Demo
Run: streamlit run app.py --server.port 8501
"""

import os, sys, re, json, csv, math
sys.path.insert(0, ".")

import numpy as np
import streamlit as st
import plotly.graph_objects as go

# ── Page config (must be first Streamlit call) ─────────────────────
st.set_page_config(
    page_title="HalluRAG",
    page_icon="🔬",
    layout="wide"
)

# ── Global CSS ─────────────────────────────────────────────────────
st.markdown("""
<style>
  body, .stApp { background-color: #0A0F1E; color: #E2E8F0; }
  .stTabs [data-baseweb="tab-list"] { background: #111827; border-radius: 8px; }
  .stTabs [data-baseweb="tab"] { color: #94A3B8; }
  .stTabs [data-baseweb="tab"][aria-selected="true"] { color: #3B82F6; }
  .card { background:#111827; border:1px solid #1E3A5F; border-radius:10px; padding:16px; margin:8px 0; }
  div[data-testid="metric-container"] { background:#111827; border:1px solid #1E3A5F; border-radius:8px; padding:12px; }
  .stTextInput input { background:#111827; color:#E2E8F0; border:1px solid #1E3A5F; }
  .stButton button { background:#3B82F6; color:white; border-radius:6px; border:none; }
</style>
""", unsafe_allow_html=True)

# ── Cached model loaders ───────────────────────────────────────────
@st.cache_resource
def get_embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("all-MiniLM-L6-v2")

@st.cache_resource
def get_reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

# ── Helpers ────────────────────────────────────────────────────────
CONSTRAINED = (
    "Answer strictly using provided documents. "
    "If not in documents say: Insufficient information."
)

def split_claims(text):
    if not text or "Insufficient" in text:
        return []
    return [s.strip() for s in re.split(r'(?<=[.!?])\s+', text.strip())
            if len(s.split()) >= 5][:6]

def score_claims(claims, docs, gt, system_letter):
    if not claims:
        return [], 0.0
    embedder_ = get_embedder()
    labels = []
    for claim in claims:
        if system_letter == "A":
            embs = embedder_.encode([claim, gt], normalize_embeddings=True)
            sim = float(np.dot(embs[0], embs[1]))
        else:
            sims = []
            for doc in docs[:3]:
                embs = embedder_.encode(
                    [claim, doc.get("text", "")[:400]],
                    normalize_embeddings=True
                )
                sims.append(float(np.dot(embs[0], embs[1])))
            sim = max(sims) if sims else 0.0
        labels.append(
            "entail" if sim >= 0.55 else
            "contradict" if sim <= 0.20 else
            "neutral"
        )
    hr = sum(1 for l in labels if l != "entail") / len(labels) * 100 if labels else 0.0
    return labels, round(hr, 1)

def rerank(q, docs, top_k=5):
    if not docs:
        return docs
    reranker_ = get_reranker()
    scores = reranker_.predict([(q, d["text"]) for d in docs])
    paired = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
    return [d for _, d in paired[:top_k]]

def load_summary():
    for path in ["results/summary_v2.csv", "results/summary.csv"]:
        if os.path.exists(path):
            rows = []
            with open(path, encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    row["avg_HR_%"]    = float(row["avg_HR_%"])
                    row["avg_CSR"]     = float(row["avg_CSR"])
                    row["avg_rouge_l"] = float(row["avg_rouge_l"])
                    try: row["k"] = int(row["k"])
                    except: row["k"] = 0
                    rows.append(row)
            return rows
    return []

def load_stats():
    path = "results/statistical_tests.json"
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}

# ── Tab layout ─────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🧪 Live Demo", "📊 Results Dashboard", "ℹ️ About"])


# ══════════════════════════════════════════════════════════════════
# TAB 1 — LIVE DEMO
# ══════════════════════════════════════════════════════════════════
with tab1:
    st.title("🔬 HalluRAG — Live Hallucination Detection")
    st.caption("Ask any AI / Data Science question to see how each system reduces hallucination")

    question = st.text_input(
        "Question",
        placeholder="e.g. What is gradient descent?",
        key="live_question",
        label_visibility="collapsed"
    )
    col_btn, _ = st.columns([1, 5])
    analyze = col_btn.button("Analyze →")

    if analyze and question.strip():
        from utils.llm_client import ask
        from retrieval.retriever import retrieve, retrieve_top20

        docs_k5    = retrieve(question, k=5)
        docs_top20 = retrieve_top20(question)
        docs_reranked = rerank(question, docs_top20)

        SYSTEMS = [
            ("A", "Baseline LLM",              "#EF4444", None,        []),
            ("B", "Standard RAG",              "#3B82F6", None,        docs_k5),
            ("C", "RAG + Constrained",         "#10B981", CONSTRAINED, docs_k5),
            ("D", "Advanced RAG",              "#F59E0B", None,        docs_reranked),
            ("E", "Adv. RAG + Constrained ★",  "#8B5CF6", CONSTRAINED, docs_reranked),
        ]

        prev_hr   = None
        hr_values = {}
        st.markdown("---")

        for letter, name, color, sys_prompt, docs in SYSTEMS:
            doc_text = "\n\n".join(
                [f"[Doc {i+1}]: {d['text'][:300]}" for i, d in enumerate(docs)]
            )
            if docs:
                user_msg = f"Documents:\n{doc_text}\n\nQuestion: {question}"
            else:
                user_msg = f"Answer in 2-3 sentences: {question}"

            with st.spinner(f"Running System {letter}..."):
                answer = ask(sys_prompt, user_msg, max_tokens=200)

            claims = split_claims(answer)
            labels, hr = score_claims(claims, docs, answer, letter)
            hr_values[letter] = hr

            st.markdown('<div class="card">', unsafe_allow_html=True)
            col_left, col_right = st.columns([3, 1])
            with col_left:
                st.markdown(f"**System {letter}** — {name}")
                st.write(answer)
                if claims:
                    for claim, lbl in zip(claims, labels):
                        icon = "✅" if lbl == "entail" else ("❌" if lbl == "contradict" else "⚠️")
                        st.caption(f"{icon} {claim[:100]}")
            with col_right:
                delta_val = round(hr - prev_hr, 1) if prev_hr is not None else None
                st.metric(
                    "Hallucination Rate",
                    f"{hr:.1f}%",
                    delta=f"{delta_val:.1f}%" if delta_val is not None else None,
                    delta_color="inverse"
                )
                st.progress(min(hr / 100, 1.0))

            if prev_hr is not None and hr < prev_hr:
                st.success(f"▼ Reduced by {prev_hr - hr:.1f}% vs previous system")

            st.markdown('</div>', unsafe_allow_html=True)
            prev_hr = hr

        # Summary bar chart
        st.markdown("### Hallucination Reduction Summary")
        colors_ = ["#EF4444", "#3B82F6", "#10B981", "#F59E0B", "#8B5CF6"]
        fig = go.Figure(go.Bar(
            x=[f"Sys {l}" for l in hr_values],
            y=list(hr_values.values()),
            marker_color=colors_,
            text=[f"{v:.1f}%" for v in hr_values.values()],
            textposition="outside"
        ))
        fig.update_layout(
            paper_bgcolor="#0A0F1E",
            plot_bgcolor="#111827",
            font_color="#E2E8F0",
            showlegend=False,
            yaxis_title="Hallucination Rate (%)",
            margin=dict(t=30, b=30)
        )
        st.plotly_chart(fig, use_container_width=True)

        vals = list(hr_values.values())
        total_red = vals[0] - vals[-1]
        st.info(f"🎯 Total reduction A → E: {total_red:.1f}% improvement")

    elif analyze and not question.strip():
        st.warning("Please enter a question first.")


# ══════════════════════════════════════════════════════════════════
# TAB 2 — RESULTS DASHBOARD
# ══════════════════════════════════════════════════════════════════
with tab2:
    st.title("📊 Results Dashboard")

    rows  = load_summary()
    stats = load_stats()

    if not rows:
        st.error("No summary CSV found. Run detection first.")
    else:
        # Detect model key in data
        models_present = list({r["model"] for r in rows})
        model_key = "claude" if "claude" in models_present else models_present[0]
        model_rows = [r for r in rows if r["model"] == model_key]

        # Sort by system letter
        sys_order = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}
        model_rows.sort(key=lambda r: sys_order.get(r["system"], 9))

        # ── Metric cards ───────────────────────────────────────────
        a_row = next((r for r in model_rows if r["system"] == "A"), None)
        e_row = next((r for r in model_rows if r["system"] == "E"), None)
        a_hr  = a_row["avg_HR_%"] if a_row else 0
        e_hr  = e_row["avg_HR_%"] if e_row else 0
        total_red = round(a_hr - e_hr, 1)

        cohens_h_ab = stats.get("A_vs_B", {}).get("cohens_h", "—")

        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("System A HR% (Baseline)", f"{a_hr:.1f}%", help="No retrieval — raw LLM")
        mc2.metric("System E HR% (Novel)",    f"{e_hr:.1f}%", help="Best mitigation system")
        mc3.metric("Total Reduction",         f"{total_red:.1f}pp")
        mc4.metric("Cohen's h (A→B)",         str(cohens_h_ab), help="Effect size: large > 0.5")

        st.markdown("---")

        # ── HR bar chart ───────────────────────────────────────────
        st.subheader("Hallucination Rate by System")
        sys_labels = [r["system"] for r in model_rows]
        sys_hrs    = [r["avg_HR_%"] for r in model_rows]
        color_map  = {"A": "#EF4444", "B": "#3B82F6", "C": "#10B981", "D": "#F59E0B", "E": "#8B5CF6"}
        bar_colors = [color_map.get(s, "#64748B") for s in sys_labels]

        fig_bar = go.Figure(go.Bar(
            x=[f"System {s}" for s in sys_labels],
            y=sys_hrs,
            marker_color=bar_colors,
            text=[f"{v:.1f}%" for v in sys_hrs],
            textposition="outside"
        ))
        fig_bar.update_layout(
            paper_bgcolor="#0A0F1E", plot_bgcolor="#111827",
            font_color="#E2E8F0", showlegend=False,
            yaxis_title="Hallucination Rate (%)",
            margin=dict(t=20, b=20), height=380
        )
        st.plotly_chart(fig_bar, use_container_width=True)

        # ── All metrics table ──────────────────────────────────────
        st.subheader("All Metrics")
        import pandas as pd
        df = pd.DataFrame(model_rows)[["system", "model", "k", "avg_HR_%", "avg_CSR", "avg_rouge_l"]]
        df.columns = ["System", "Model", "k", "HR%", "CSR", "ROUGE-L"]
        st.dataframe(df.style.background_gradient(subset=["HR%"], cmap="RdYlGn_r"), use_container_width=True)

        st.markdown("---")

        # ── Statistical tests table ────────────────────────────────
        if stats:
            st.subheader("Statistical Tests (Cohen's h)")
            stat_rows = []
            for pair, val in stats.items():
                stat_rows.append({
                    "Comparison":  pair.replace("_vs_", " → "),
                    "HR System 1": f"{val['HR_system1']:.1f}%",
                    "HR System 2": f"{val['HR_system2']:.1f}%",
                    "Delta":       f"{val['HR_reduction']:+.1f}pp",
                    "Cohen's h":   f"{val['cohens_h']:.3f}",
                    "Effect Size": val["effect_size"].upper()
                })
            st.dataframe(pd.DataFrame(stat_rows), use_container_width=True)

        st.markdown("---")

        # ── Figures gallery ────────────────────────────────────────
        st.subheader("Experiment Figures")
        fig_dir  = "results/figures"
        fig_files = sorted([f for f in os.listdir(fig_dir) if f.endswith(".png")]) \
                    if os.path.isdir(fig_dir) else []

        if fig_files:
            cols = st.columns(2)
            for i, fname in enumerate(fig_files):
                with cols[i % 2]:
                    st.image(
                        os.path.join(fig_dir, fname),
                        caption=fname.replace(".png", "").replace("_", " ").title(),
                        width=700
                    )
        else:
            st.info("No figures found in results/figures/")


# ══════════════════════════════════════════════════════════════════
# TAB 3 — ABOUT
# ══════════════════════════════════════════════════════════════════
with tab3:
    st.title("About This Research")

    # Project info cards
    st.markdown("""
<div class="card">
  <h3 style="color:#3B82F6; margin:0">HalluRAG: Mitigating Hallucinations in Retrieval-Augmented Generation</h3>
  <p style="color:#94A3B8; margin:4px 0 0 0">A systematic evaluation of 5 progressive RAG pipeline configurations on 1000 AI/DS questions</p>
</div>
""", unsafe_allow_html=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("""
<div class="card">
  <b style="color:#E2E8F0">Student</b><br>
  <span style="color:#3B82F6; font-size:1.1em">Praveen Agrawal</span><br>
  <span style="color:#94A3B8">IIIT Lucknow &nbsp;|&nbsp; M.Sc. Data Science</span>
</div>
""", unsafe_allow_html=True)
    with col_b:
        st.markdown("""
<div class="card">
  <b style="color:#E2E8F0">Supervisor</b><br>
  <span style="color:#3B82F6; font-size:1.1em">Dr. Abhinesh Kaushik</span><br>
  <span style="color:#94A3B8">IIIT Lucknow</span>
</div>
""", unsafe_allow_html=True)

    st.markdown("---")

    # Pipeline diagram
    st.subheader("Pipeline Architecture")
    st.code("""
System A  ──  Baseline LLM (no retrieval)
    |
    └─► +FAISS retrieval (k=5)
System B  ──  Standard RAG
    |
    └─► +Constrained system prompt
System C  ──  RAG + Constrained Prompt
    |
    └─► +Reranker (CrossEncoder ms-marco)
System D  ──  Advanced RAG (quote-close prompt)
    |
    └─► +Post-hoc claim filtering
System E  ──  Advanced RAG + Claim Filtering [NOVEL] ★
""", language="text")

    st.markdown("---")

    # System descriptions
    st.subheader("System Descriptions")
    systems_info = [
        ("A", "#EF4444", "Baseline LLM",
         "Raw LLM output with no retrieval. Measures the model's built-in hallucination rate."),
        ("B", "#3B82F6", "Standard RAG (k=5)",
         "FAISS retrieval of top-5 passages injected into prompt. Standard RAG baseline."),
        ("C", "#10B981", "RAG + Constrained Prompt",
         "Same retrieval as B, but system prompt forces the model to answer ONLY from documents."),
        ("D", "#F59E0B", "Advanced RAG (Quote-close)",
         "Top-20 candidates reranked by CrossEncoder, quote-close prompt nudges close paraphrasing."),
        ("E", "#8B5CF6", "Adv. RAG + Claim Filtering [NOVEL]",
         "System D output filtered post-hoc: each sentence checked for document support before output."),
    ]
    for letter, color, name, desc in systems_info:
        with st.expander(f"System {letter} — {name}"):
            st.markdown(f"<span style='color:{color}'>{desc}</span>", unsafe_allow_html=True)

    st.markdown("---")

    # Key formulas
    st.subheader("Key Formulas")
    col_f1, col_f2, col_f3 = st.columns(3)
    with col_f1:
        st.markdown("**Hallucination Rate**")
        st.latex(r"HR = \frac{U}{T} \times 100")
        st.caption("U = unsupported claims, T = total claims")
    with col_f2:
        st.markdown("**Claim Support Rate**")
        st.latex(r"CSR = \frac{S}{T}")
        st.caption("S = supported (entailed) claims")
    with col_f3:
        st.markdown("**Cohen's h**")
        st.latex(r"h = 2\arcsin\!\sqrt{p_1} - 2\arcsin\!\sqrt{p_2}")
        st.caption("Effect size for proportion differences")

    st.markdown("---")

    # Key findings from stats
    stats = load_stats()
    if stats:
        st.subheader("Key Findings")
        ab = stats.get("A_vs_B", {})
        de = stats.get("D_vs_E", {})
        be = stats.get("B_vs_D", {})

        findings = [
            f"**A → B (Adding Retrieval):** HR drops {ab.get('HR_reduction', 0):.1f}pp — "
            f"Cohen's h = {ab.get('cohens_h', 0):.3f} ({ab.get('effect_size','').upper()} effect)",
            f"**B → D (Advanced RAG):** HR drops {be.get('HR_reduction', 0):.1f}pp — "
            f"Cohen's h = {be.get('cohens_h', 0):.3f} ({be.get('effect_size','').upper()} effect)",
            f"**D → E (Claim Filtering):** HR drops {de.get('HR_reduction', 0):.1f}pp — "
            f"Cohen's h = {de.get('cohens_h', 0):.3f} ({de.get('effect_size','').upper()} effect)",
        ]
        for f in findings:
            st.markdown(f"- {f}")

        a_hr = stats.get("A_vs_B", {}).get("HR_system1", 0)
        e_hr_val = stats.get("D_vs_E", {}).get("HR_system2", 0)
        st.success(
            f"Overall: System A hallucinated at {a_hr:.1f}% — "
            f"System E reduced this to {e_hr_val:.1f}% "
            f"({a_hr - e_hr_val:.1f}pp total reduction)"
        )

    st.markdown("---")
    st.caption("Built with Streamlit · FAISS · SentenceTransformers · Groq llama-3.1-8b-instant · Claude Haiku fallback")
