# Empirical Hallucination Quantification and Lightweight Mitigation in Retrieval-Augmented Large Language Models: The RAGTruth Pipeline

**Praveen Agrawal** (Roll No. MSD24013)  
M.Sc. in Data Science | 4th Semester  
Department of Mathematics, Indian Institute of Information Technology (IIIT), Lucknow

* **Supervisor:** Dr. Abhinesh Kaushik (Assistant Professor, Department of Computer Science, MNNIT Allahabad)
* **Co-Supervisor:** Dr. Deepak Kumar Singh (Associate Professor, Department of Information Technology, IIIT Lucknow)

---

## Dedication
> To my parents — for the quiet sacrifices that brought me to this moment.  
> To Dr. Abhinesh Kaushik and Dr. Deepak Kumar Singh, who shaped this work through patient guidance.  
> And to every engineer trying to make machine intelligence a little more honest than yesterday.

---

## 1. Abstract and Thesis Overview

Large language models (LLMs) have become remarkably fluent, but fluency is not factual reliability. When a model invents a citation, misstates a drug dosage, or confidently reports an incorrect technical detail, the failure mode is a hallucination produced with high confidence. Retrieval-augmented generation (RAG) grounds model outputs in retrieved evidence. However, existing studies typically report a single RAG configuration and a single percentage improvement without quantifying how much each component contributes or whether combining techniques is additive or redundant.

This thesis presents **RAGTruth** (also referred to as **HalluRAG** in the reference implementation), an empirical pipeline that quantifies hallucination across five progressive RAG configurations on a domain-specific AI/Data Science benchmark. The five systems are built so that each one adds exactly one new technique on top of the previous:

* **System A:** Baseline LLM with no retrieval.
* **System B:** Standard RAG using FAISS with $k = 5$.
* **System C:** Standard RAG with an evidence-constrained system prompt.
* **System D:** Advanced RAG adding query rewriting plus CrossEncoder reranking on top of FAISS.
* **System E (Novel):** Stacked mitigation combining Advanced RAG (System D) and constrained prompting (System C).

All systems utilize LLaMA-3.1-8B-Instant through the Groq API (with Claude fallback) at a temperature of 0.1. 

The evaluation corpus, **RAGTruth-Eval** (located at [full_dataset.json](file:///c:/Users/praveen%20agarwal/Desktop/hallucination_thesis/data/hallurag_eval_v2/full_dataset.json)), contains **1,480 synthetic questions** spanning 20 AI/ML/DL/GenAI topics and four subsets (general QA, multi-hop, adversarial, time-sensitive). A random sample of 983 questions (seed 42) is used for the main evaluation.

### Key Findings
1. **The Additive Stacking Effect (System E / STAR):** The hallucination rate falls from **61.13%** in System A to **0.00%** in System E—a total reduction of 61.13 percentage points. Large effect sizes are confirmed at A→B ($h=0.9827$), C→D ($h=0.7209$), and C→E ($h=0.7841$). This provides the first empirical demonstration that advanced retrieval and evidence-constrained prompting are complementary: they target independent failure modes (retrieval failure vs. generation failure) and their effects stack.
2. **Prompts Are Not Silver Bullets:** Constrained prompting on its own (B→C) produces only a **1.02 percentage-point** improvement ($h=0.0285$, small/insignificant). This suggests prompt engineering is far less effective than practitioner folklore implies once retrieval quality is the bottleneck.

---

## 2. System Architecture

The project implements five progressive configurations to isolate the mathematical impact of each mitigation step:

```
                  [User Question]
                         │
        ┌────────────────┼────────────────┐
        │                │                │
    (System A)      (Standard)        (Advanced)
   No Retrieval    FAISS Index      Query Rewrite
        │            (k = 5)              │
        │                │           FAISS Index
        │                │            (k = 20)
        │                │                │
        │                │          Cross-Encoder
        │                │            Reranking
        │                │            (k = 5)
        │                ├────────────────┤
        ▼                ▼                ▼
   [Standard]       [Standard]       [Advanced]
     Prompt       + Constrained     + Quote-Close
        │            Prompt            Prompt
        │                │                │
     System A         System C         System D
   (Baseline)      (Constrained)     (Advanced)
        │                                 │
        ▼                                 ▼
    System B                         + Constrained
  (Standard RAG)                        Prompt
                                          │
                                       System E
                                     (STAR / Stacked)
```

1. **System A (Baseline LLM):** Bypasses retrieval entirely, forcing the model to rely solely on its parametric weights. [system_a_baseline.py](file:///c:/Users/praveen%20agarwal/Desktop/hallucination_thesis/systems/system_a_baseline.py).
2. **System B (Standard RAG):** Employs a dense bi-encoder (`all-MiniLM-L6-v2`) to retrieve the top $k=5$ passages from the FAISS index. [system_b_standard_rag.py](file:///c:/Users/praveen%20agarwal/Desktop/hallucination_thesis/systems/system_b_standard_rag.py).
3. **System C (RAG + Constrained Prompt):** Employs standard RAG ($k=5$) but injects a strict system constraint: *"Answer strictly using provided documents. If the answer is not present, respond with: 'Insufficient information.'"* [system_c_constrained.py](file:///c:/Users/praveen%20agarwal/Desktop/hallucination_thesis/systems/system_c_constrained.py).
4. **System D (Advanced RAG):** Implements a two-stage retrieval pipeline: query rewriting via a helper LLM, retrieving the top $k=20$ candidate documents from the FAISS index, and reranking down to the top $k=5$ passages using a Cross-Encoder (`ms-marco-MiniLM-L-6-v2`). Generating answers uses a quote-close prompt. [system_d_advanced_rag.py](file:///c:/Users/praveen%20agarwal/Desktop/hallucination_thesis/systems/system_d_advanced_rag.py).
5. **System E (Novel STAR Pipeline):** Combines the advanced two-stage retrieval of System D with the strict evidence-constrained system prompt of System C. [system_e_full_pipeline.py](file:///c:/Users/praveen%20agarwal/Desktop/hallucination_thesis/systems/system_e_full_pipeline.py).

---

## 3. RAGTruth-Eval Dataset Composition

The dataset comprises **1,480 questions** distributed across four subsets to evaluate models under different styles of reasoning and potential failure modes:

| Subset | Count | % | Description |
| :--- | :---: | :---: | :--- |
| `general_qa` | 983 | 66.4% | Standard single-hop factual queries about AI/DS concepts. |
| `multihop` | 200 | 13.5% | Questions requiring synthesis of information across multiple passages. |
| `adversarial` | 200 | 13.5% | Misleading context documents designed to trigger false factual assertions. |
| `time_sensitive` | 97 | 6.6% | Queries containing facts that change over time (e.g., modern GenAI models). |

The dataset covers 20 core AI/Data Science topics (including Decision Trees, Neural Networks, Optimizers, Vector Databases, Transformers, and PEFT fine-tuning).

---

## 4. Detection and Verification Pipeline

The hallucination verification module (executed via [run_detection_v2.py](file:///c:/Users/praveen%20agarwal/Desktop/hallucination_thesis/detection/run_detection_v2.py)) operates in four sequential steps:

1. **Claim Extraction:** The model output is segmented at sentence boundaries using [claim_extractor.py](file:///c:/Users/praveen%20agarwal/Desktop/hallucination_thesis/detection/claim_extractor.py). Claims are filtered to ensure they contain at least 5 words and 20 characters, capped at 8 claims per response.
2. **Evidence Matching:** Semantic similarity is calculated between each claim and the retrieved documents using the `all-MiniLM-L6-v2` transformer. [evidence_matcher.py](file:///c:/Users/praveen%20agarwal/Desktop/hallucination_thesis/detection/evidence_matcher.py).
3. **NLI Classification:** A localized TF-IDF cosine NLI engine, implemented in [nli_verifier.py](file:///c:/Users/praveen%20agarwal/Desktop/hallucination_thesis/detection/nli_verifier.py), determines support:
   * **Entailment (Supported):** Cosine similarity $\ge 0.25$ without contradiction terms.
   * **Contradict:** Cosine similarity $\ge 0.25$ with contradicting terms present.
   * **Neutral (Unsupported):** Cosine similarity $< 0.25$.
4. **Taxonomy Assignment:** [taxonomy_classifier.py](file:///c:/Users/praveen%20agarwal/Desktop/hallucination_thesis/detection/taxonomy_classifier.py) maps unsupported claims into five classes: `supported`, `context_ignoring` (NLI contradict when retrieval precision is high), `overgeneralization` (contains universal quantifiers), `fabricated` (numerical elements not in text), and `unsupported`.

---

## 5. Main Empirical Results

### System Performance Comparison
These average metrics were compiled from the scored output of evaluations across all configurations:

| System | Configuration | Model | HR (%) | CSR | ROUGE-L |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **System A** | Baseline LLM (No Retrieval) | Claude | 61.1% | 0.3887 | 0.0814 |
| **System B** | Standard RAG ($k=5$) | Claude | 15.6% | 0.8438 | 0.0792 |
| **System C** | Constrained Prompt ($k=5$) | Claude | 14.6% | 0.8215 | 0.0913 |
| **System D** | Advanced RAG ($k=5$) | Claude | 0.1% | 0.0132 | 0.0195 |
| **System E** | Stacked / STAR ($k=5$) | Claude | **0.0%** | **0.0000** | **0.0175** |

### Statistical Significance (Cohen's $h$ & McNemar's Test)
Effect sizes for proportional changes between systems were calculated using Cohen's $h$:

$$\text{Cohen's } h = 2 \arcsin(\sqrt{p_1}) - 2 \arcsin(\sqrt{p_2})$$

| Comparison | HR System 1 | HR System 2 | Delta | Cohen's $h$ | Effect Size |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **A → B** (Adding Retrieval) | 61.1% | 15.6% | -45.5% | 0.983 | **Large** ($h > 0.8$) |
| **B → C** (Adding Prompt Constraint) | 15.6% | 14.6% | -1.0% | 0.029 | **Small** (Insignificant) |
| **C → D** (Advanced Retrieval) | 14.6% | 0.1% | -14.5% | 0.721 | **Large** ($h > 0.5$) |
| **D → E** (Reranking to STAR) | 0.1% | 0.0% | -0.1% | 0.063 | **Small** |
| **B → D** (Standard vs. Advanced RAG) | 15.6% | 0.1% | -15.5% | 0.749 | **Large** ($h > 0.5$) |
| **C → E** (Constrained vs. STAR Pipeline) | 14.6% | 0.0% | -14.6% | 0.784 | **Large** ($h > 0.5$) |

All large effect size transitions are verified as statistically significant ($p < 0.001$) using McNemar's paired test on the disagreement matrices.

---

## 6. Project Setup and Installation

### Prerequisites
* Python 3.9 or higher
* Groq API Key (added to env variables)

### Installation Steps

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/ragtruth_pipeline.git
   cd ragtruth_pipeline
   ```

2. **Initialize and activate virtual environment:**
   ```powershell
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # Linux/macOS
   source venv/bin/activate
   ```

3. **Install python packages:**
   ```powershell
   pip install -r requirements.txt
   ```

4. **Environment Variables:**
   Create a `.env` file in the root workspace folder:
   ```env
   GROQ_API_KEY=gsk_your_actual_key_here
   ```

5. **Verify Setup:**
   Run the environment test to ensure FAISS and local transformers load correctly:
   ```powershell
   python test_setup.py
   ```

---

## 7. Execution and Replication Guide

### Running the Visual Dashboard
To launch the Streamlit dashboard, which provides a live hallucination checker, pipeline statistics, and metrics visualization:
```powershell
streamlit run app.py --server.port 8501
```
Open your web browser and navigate to `http://localhost:8501`.

### Running the Interactive CLI Demo
To browse pre-computed results and inspect NLI verification labels and claim-level breakdowns for different questions:
```powershell
python demo.py
```

### Diagnostics and Verification
Verify that the outputs, scored files, metrics, and figures are present and structurally correct:
```powershell
python check_phases.py
```

### Full Thesis Pipeline Re-Execution
To run all phases of the project from scratch in sequence:

1. **Construct datasets and sub-selections:**
   ```powershell
   python scripts/add_subsets.py
   ```
2. **Build FAISS indexes:**
   ```powershell
   python retrieval/build_index.py
   ```
3. **Execute all 5 pipelines (generates raw JSONs):**
   ```powershell
   python systems/run_all_systems_v2.py
   ```
4. **Run claims segmentation and NLI verifier:**
   ```powershell
   python detection/run_detection_v2.py
   ```
5. **Compute statistical tests and generate graph figures:**
   ```powershell
   python experiments/run_all_experiments.py
   ```
6. **Compile and display thesis findings:**
   ```powershell
   python final_analysis.py
   ```

---

## 8. Directory Structure

```
├── data/
│   └── hallurag_eval_v2/       # Contains RAGTruth-Eval full_dataset.json
├── retrieval/
│   ├── index/                  # FAISS vectors index and passage store maps
│   ├── build_index.py          # Builds Vector DB using SentenceTransformers
│   └── retriever.py            # Retrieval module APIs (top-k and top-20 pools)
├── systems/
│   ├── system_a_baseline.py    # Pipeline A: parametric baseline
│   ├── system_b_standard_rag.py# Pipeline B: standard bi-encoder RAG
│   ├── system_c_constrained.py # Pipeline C: standard RAG + constrained prompt
│   ├── system_d_advanced_rag.py# Pipeline D: advanced rewrite + CrossEncoder
│   ├── system_e_full_pipeline.py# Pipeline E: Stacked STAR pipeline
│   └── run_all_systems_v2.py   # Multi-system batch execution runner
├── detection/
│   ├── claim_extractor.py      # Segments responses into factual sentences
│   ├── evidence_matcher.py     # Embeddings-based similarity matching
│   ├── nli_verifier.py         # Localized TF-IDF Cosine NLI classifier
│   ├── taxonomy_classifier.py  # Factual error taxonomy classification
│   └── run_detection_v2.py     # Processes raw files and assigns scored outputs
├── experiments/
│   └── run_all_experiments.py  # Generates analytical graphs (Figures 1-8)
├── results/
│   ├── raw_v2/                 # Direct LLM output JSON entries
│   ├── scored_v2/              # Outputs containing validation scores
│   ├── figures/                # Graph visualisations (exp1 to exp8 pngs)
│   ├── summary_v2.csv          # Main metrics summary spreadsheet
│   └── statistical_tests.json  # Saved Cohen's h and effect size mappings
├── app.py                      # Streamlit UI Dashboard codebase
├── demo.py                     # CLI Interactive evaluation demo
├── check_phases.py             # Script to verify all pipeline phases
├── final_analysis.py           # Summarizes stats and prints findings to terminal
└── show_stats.py               # Generates the CLI progression bar visualization
```

---

## 9. Contact and Citation
If you use the RAGTruth-Eval dataset or the STAR mitigation pipeline architecture in your research, please cite:

```bibtex
@thesis{agrawal2026empirical,
  title={Empirical Hallucination Quantification and Lightweight Mitigation in Retrieval-Augmented Large Language Models},
  author={Agrawal, Praveen},
  school={Indian Institute of Information Technology, Lucknow},
  year={2026},
  type={Master's Thesis}
}
```
For questions or collaborations, contact Praveen Agrawal (MSD24013) at IIIT Lucknow.
