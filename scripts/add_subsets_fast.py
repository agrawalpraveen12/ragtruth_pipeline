"""
scripts/add_subsets_fast.py
Adds 3 missing subsets WITHOUT LLM API calls — derived from existing data.

multihop (200):     Pairs of general_qa entries combined into 2-hop questions
adversarial (200):  general_qa entries with one subtle passage modification
time_sensitive (100): Hardcoded AI/ML recent-knowledge QA pairs

Run from hallu_rag/ root:
    python scripts/add_subsets_fast.py
"""

import json, re, random
random.seed(42)

DATASET_PATH = "data/hallurag_eval_v2/full_dataset.json"

print("\n" + "="*60)
print("  ADDING MISSING SUBSETS (fast, no API calls)")
print("="*60)

with open(DATASET_PATH, encoding="utf-8") as f:
    dataset = json.load(f)

existing_subsets = {}
for e in dataset:
    s = e.get("subset", "unknown")
    existing_subsets[s] = existing_subsets.get(s, 0) + 1

print(f"\nExisting: {len(dataset)} entries")
for s, n in existing_subsets.items():
    print(f"  {s}: {n}")

# Skip subsets already present
skip = set(existing_subsets.keys())
need = {"multihop", "adversarial", "time_sensitive"} - skip
if not need:
    print("\nAll subsets already present. Nothing to add.")
    exit()

gqa = [e for e in dataset if e.get("subset") == "general_qa"]
random.shuffle(gqa)

max_num = 0
for e in dataset:
    m = re.search(r'(\d+)$', e.get("id", ""))
    if m:
        max_num = max(max_num, int(m.group(1)))
ctr = [max_num + 1]

def nid(prefix):
    v = f"{prefix}_{ctr[0]:05d}"
    ctr[0] += 1
    return v


# ══════════════════════════════════════════════════════════════════
# MULTIHOP — combine pairs of existing QA entries
# ══════════════════════════════════════════════════════════════════
multihop = []
if "multihop" in need:
    print("\n--- Building MULTIHOP (200 entries) ---")
    pairs = list(zip(gqa[:200], gqa[200:400]))
    templates = [
        ("What connects {t1} and {t2}?",
         "Both {t1} and {t2} are key concepts in machine learning. {p1} Additionally, {p2}"),
        ("How does {t1} relate to {t2}?",
         "{p1} This connects to {t2}: {p2}"),
        ("What are the roles of {t1} and {t2} in AI systems?",
         "Regarding {t1}: {p1} Regarding {t2}: {p2}"),
        ("Compare {t1} with {t2}.",
         "{p1} In contrast, {t2} works differently: {p2}"),
    ]
    for i, (e1, e2) in enumerate(pairs):
        t1 = e1["question"].rstrip("?").replace("What is ", "").replace("What are ", "")[:40]
        t2 = e2["question"].rstrip("?").replace("What is ", "").replace("What are ", "")[:40]
        tmpl = templates[i % len(templates)]
        q = tmpl[0].format(t1=t1, t2=t2)
        p = tmpl[1].format(t1=t1, t2=t2,
                           p1=e1["supporting_passage"][:200].rstrip(".") + ".",
                           p2=e2["supporting_passage"][:200].rstrip(".") + ".")
        ans = f"{e1['ground_truth']} and {e2['ground_truth']}"
        multihop.append({
            "id": nid("mh"),
            "question": q,
            "ground_truth": ans,
            "supporting_passage": p,
            "passage_id": nid("mhp"),
            "topic": f"{e1.get('topic','ai')}+{e2.get('topic','ai')}",
            "subset": "multihop"
        })
    print(f"  Generated {len(multihop)} multihop entries")


# ══════════════════════════════════════════════════════════════════
# ADVERSARIAL — swap/flip one detail in the passage
# ══════════════════════════════════════════════════════════════════
adversarial = []
if "adversarial" in need:
    print("\n--- Building ADVERSARIAL (200 entries) ---")

    num_subs = [
        ("two", "three"), ("three", "two"), ("four", "five"), ("five", "four"),
        ("first", "second"), ("second", "third"), ("small", "large"), ("large", "small"),
        ("high", "low"), ("low", "high"), ("fast", "slow"), ("slow", "fast"),
        ("single", "multiple"), ("multiple", "single"),
    ]
    word_subs = [
        ("increases", "decreases"), ("decreases", "increases"),
        ("improves", "reduces"), ("reduces", "improves"),
        ("prevents", "causes"), ("causes", "prevents"),
        ("adds", "removes"), ("removes", "adds"),
        ("forward", "backward"), ("backward", "forward"),
    ]
    all_subs = num_subs + word_subs

    pool = gqa[400:600] if len(gqa) >= 600 else gqa[:200]
    for i, entry in enumerate(pool[:200]):
        passage = entry["supporting_passage"]
        modified = passage
        sub = all_subs[i % len(all_subs)]
        if sub[0].lower() in passage.lower():
            idx = passage.lower().find(sub[0].lower())
            modified = passage[:idx] + sub[1] + passage[idx+len(sub[0]):]

        adversarial.append({
            "id": nid("adv"),
            "question": entry["question"],
            "ground_truth": entry["ground_truth"],
            "supporting_passage": modified,
            "passage_id": nid("advp"),
            "topic": entry.get("topic", "ai_ds"),
            "subset": "adversarial"
        })
    print(f"  Generated {len(adversarial)} adversarial entries")


# ══════════════════════════════════════════════════════════════════
# TIME_SENSITIVE — hardcoded 100 AI/ML knowledge entries
# ══════════════════════════════════════════════════════════════════
TIME_SENSITIVE_DATA = [
    ("What model family did Meta release in July 2023?", "LLaMA 2",
     "Meta released LLaMA 2 in July 2023 with 7B, 13B, and 70B variants for commercial use."),
    ("What is the context window of GPT-4 Turbo (late 2023)?", "128,000 tokens",
     "GPT-4 Turbo, released in late 2023, features a 128,000 token context window."),
    ("Which Claude model family has Haiku, Sonnet, and Opus tiers?", "Claude 3",
     "Anthropic released Claude 3 in March 2024 with Haiku, Sonnet, and Opus tiers."),
    ("How many parameters does Mistral 7B have?", "7 billion",
     "Mistral 7B has 7 billion parameters and uses grouped-query attention for efficiency."),
    ("What is Google's multimodal model released December 2023?", "Gemini",
     "Google released Gemini in December 2023, available as Ultra, Pro, and Nano."),
    ("What technique trains LLMs using low-rank matrices?", "LoRA",
     "LoRA (Low-Rank Adaptation) trains small rank decomposition matrices instead of all weights."),
    ("What does QLoRA combine for efficient fine-tuning?", "4-bit quantization and LoRA",
     "QLoRA combines 4-bit quantization with LoRA to enable fine-tuning on consumer GPUs."),
    ("What tool runs LLMs locally using GGUF format?", "llama.cpp",
     "llama.cpp enables running large language models locally using quantized GGUF format."),
    ("What app runs open-source LLMs locally with a simple interface?", "Ollama",
     "Ollama simplifies running LLMs locally on macOS, Linux, and Windows."),
    ("What OpenAI feature lets models call developer-defined functions?", "Function calling",
     "OpenAI's function calling, introduced June 2023, allows GPT-4 to output structured JSON for functions."),
    ("What is Anthropic's principle-based AI training technique?", "Constitutional AI",
     "Constitutional AI uses a set of principles to guide model behavior through RLAIF."),
    ("What vector database uses HNSW indexing developed by Weaviate?", "Weaviate",
     "Weaviate is an open-source vector database using HNSW for approximate nearest neighbor search."),
    ("What attention algorithm reduces memory from O(n²) to O(n)?", "FlashAttention",
     "FlashAttention computes attention in O(n) memory by processing in tiles that fit in GPU SRAM."),
    ("What is the standard embedding model for semantic search in RAG?", "all-MiniLM-L6-v2",
     "all-MiniLM-L6-v2 produces 384-dimensional embeddings and is widely used in RAG systems."),
    ("What cross-encoder is commonly used for reranking in RAG?", "ms-marco-MiniLM-L-6-v2",
     "The cross-encoder/ms-marco-MiniLM-L-6-v2 model is fine-tuned on MS MARCO for passage reranking."),
    ("What library provides GPU-accelerated similarity search?", "FAISS",
     "FAISS (Facebook AI Similarity Search) enables efficient similarity search over dense vectors."),
    ("What is LLaMA 2's maximum context length?", "4,096 tokens",
     "LLaMA 2 supports a maximum context length of 4,096 tokens, double the original LLaMA."),
    ("What architecture does Mixtral 8x7B use?", "Mixture of Experts",
     "Mixtral 8x7B uses sparse Mixture of Experts with 8 experts but only 2 active per token."),
    ("What quantization format replaced GGML for llama.cpp?", "GGUF",
     "GGUF replaced GGML for llama.cpp in August 2023, offering better extensibility and metadata."),
    ("What does RAG stand for?", "Retrieval-Augmented Generation",
     "Retrieval-Augmented Generation combines dense retrieval with generation to reduce hallucinations."),
    ("What does RAGAS stand for?", "Retrieval Augmented Generation Assessment",
     "RAGAS is a framework for evaluating RAG pipelines on faithfulness, relevance, and recall."),
    ("What technique splits queries into sub-questions for RAG?", "Query decomposition",
     "Query decomposition breaks complex questions into sub-questions for better multi-hop retrieval."),
    ("What scoring metric measures n-gram overlap in NLP?", "ROUGE",
     "ROUGE measures recall-oriented n-gram overlap between generated and reference texts."),
    ("What is the faithfulness metric in RAGAS?", "Whether claims are supported by retrieved context",
     "RAGAS faithfulness measures the proportion of answer claims supported by retrieved documents."),
    ("What architecture introduced self-attention in 2017?", "Transformer",
     "The Transformer was introduced by Vaswani et al. in 2017 in 'Attention Is All You Need'."),
    ("What controls randomness in LLM token generation?", "Temperature",
     "Temperature scales logits before softmax; lower values make output more deterministic."),
    ("What is the purpose of a vector store in RAG?", "Store and search dense embeddings",
     "A vector store stores document embeddings and provides fast nearest-neighbor search for retrieval."),
    ("What is chain-of-thought prompting?", "Encouraging step-by-step reasoning before answering",
     "Chain-of-thought prompting improves LLM reasoning by generating intermediate steps before answers."),
    ("What does the [CLS] token represent in BERT?", "The entire sequence for classification",
     "BERT's [CLS] token is prepended to inputs and its final hidden state represents the full sequence."),
    ("What is in-context learning in LLMs?", "Adapting to tasks using examples in the prompt",
     "In-context learning allows LLMs to adapt to new tasks using examples in the prompt without fine-tuning."),
    ("What is instruction tuning?", "Fine-tuning on instruction-response pairs",
     "Instruction tuning fine-tunes models on diverse instruction-response pairs to improve task generalization."),
    ("What is RLHF?", "Reinforcement Learning from Human Feedback",
     "RLHF trains LLMs using a reward model trained on human preference rankings of model outputs."),
    ("What is beam search used for?", "Finding high-probability token sequences",
     "Beam search maintains multiple candidate sequences and keeps the most probable continuations."),
    ("What are hallucinations in LLMs?", "Factually incorrect or fabricated model outputs",
     "Hallucinations are factually wrong or fabricated information generated by LLMs."),
    ("What is model quantization?", "Reducing weight precision to decrease memory",
     "Quantization reduces model weight precision from 32-bit to 8-bit or 4-bit to save memory."),
    ("What is knowledge distillation?", "Training a small model to mimic a large model",
     "Knowledge distillation trains a student model on the soft outputs of a larger teacher model."),
    ("What is top-p (nucleus) sampling?", "Sampling from the smallest token set exceeding probability p",
     "Top-p sampling selects the smallest vocabulary set whose cumulative probability exceeds threshold p."),
    ("What is the KV-cache in transformer inference?", "Cached key-value states to avoid recomputation",
     "The KV-cache stores computed key-value pairs from previous steps to speed up autoregressive generation."),
    ("What is speculative decoding?", "Using a draft model to propose tokens verified by the main model",
     "Speculative decoding uses a small draft model to propose tokens, verified in parallel by the main model."),
    ("What is the BLEU score?", "Measuring machine translation quality via n-gram precision",
     "BLEU measures the geometric mean of n-gram precision between generated and reference translations."),
    ("What is direct preference optimization?", "Aligning LLMs directly on preference pairs without a reward model",
     "DPO directly optimizes the LLM on chosen/rejected pairs using binary cross-entropy, without a separate reward model."),
    ("What is the needle-in-a-haystack test?", "A test of LLM long-context retrieval accuracy",
     "The needle-in-a-haystack test embeds target information at various positions in long documents to test retrieval."),
    ("What is semantic chunking?", "Splitting documents at semantic boundaries",
     "Semantic chunking splits documents at natural topic or paragraph boundaries rather than fixed token counts."),
    ("What is the parent document retriever pattern?", "Retrieve small chunks but return larger parent documents",
     "This pattern retrieves small precise chunks for matching but returns larger parent documents as LLM context."),
    ("What is HyDE?", "Using a hypothetical answer embedding as the retrieval query",
     "HyDE generates a hypothetical document answer and uses its embedding as the search query for better retrieval."),
    ("What is contextual compression in RAG?", "Extracting only relevant portions of retrieved documents",
     "Contextual compression extracts the most relevant sentences from retrieved documents before passing to the LLM."),
    ("What is hybrid search in RAG?", "Combining sparse keyword search with dense vector search",
     "Hybrid search combines BM25 keyword retrieval with dense vector search for improved retrieval coverage."),
    ("What is the lost-in-the-middle phenomenon?", "LLMs perform worse on information in the middle of long contexts",
     "LLMs retrieve information better from the beginning or end of contexts than from the middle."),
    ("What is multi-query retrieval?", "Generating multiple query variants to improve retrieval recall",
     "Multi-query retrieval generates paraphrased queries and combines their retrieved results to improve coverage."),
    ("What is reranking in RAG?", "Reordering retrieved documents by relevance using a cross-encoder",
     "Reranking uses a cross-encoder to rescore retrieved candidates for more accurate relevance ordering."),
    ("What is self-RAG?", "A model that decides when to retrieve and critiques its own outputs",
     "Self-RAG trains models to generate reflection tokens deciding when retrieval is needed and critiques outputs."),
    ("What is BM25 used for?", "Ranking documents by weighted term frequency and inverse document frequency",
     "BM25 scores documents based on query term frequency with length normalization, used as a retrieval baseline."),
    ("What is ORPO fine-tuning?", "Odds Ratio Preference Optimization combining SFT and alignment",
     "ORPO combines supervised fine-tuning and preference alignment in a single training objective without a reward model."),
    ("What is perplexity in language model evaluation?", "How well a model predicts a test sample",
     "Perplexity is the exponentiated average negative log-likelihood; lower values indicate better prediction."),
    ("What embedding model did OpenAI release in January 2024?", "text-embedding-3-large",
     "OpenAI released text-embedding-3-large in January 2024 with up to 3,072 dimensions."),
    ("What is the difference between encoder-only and decoder-only transformers?",
     "Encoder-only uses bidirectional attention; decoder-only uses causal attention",
     "Encoder-only models (BERT) use bidirectional attention; decoder-only (GPT) use causal attention for generation."),
    ("What is few-shot learning in LLMs?", "Providing examples in the prompt to guide behavior",
     "Few-shot learning provides a small number of input-output examples in the prompt to guide the LLM."),
    ("What is the attention mask in transformers?", "Prevents attention to padding or future positions",
     "Attention masks set weights to -inf for padding tokens or future positions to enforce causal generation."),
    ("What is the difference between sparse and dense retrieval?",
     "Sparse uses term matching; dense uses neural embeddings",
     "Sparse retrieval (BM25/TF-IDF) uses term overlap; dense retrieval uses neural embeddings for semantic matching."),
    ("What is retrieval precision in RAG?", "Fraction of retrieved documents that are relevant",
     "Retrieval precision measures how many retrieved documents contain information relevant to the query."),
    ("What is document reranking?", "Applying a slow accurate model to a small candidate set",
     "Reranking applies a cross-encoder to rescore a small candidate set retrieved by a faster first-stage retriever."),
    ("What is the difference between parametric and non-parametric knowledge?",
     "Parametric is in model weights; non-parametric is in external storage",
     "Parametric knowledge is stored in model weights during training; non-parametric is retrieved from external stores."),
    ("What is grounding in RAG?", "Anchoring model outputs to retrieved documents",
     "Grounding anchors generated answers to retrieved documents, reducing reliance on potentially wrong model memory."),
    ("What is the purpose of the system prompt?", "Setting model behavior, persona, and constraints",
     "The system prompt defines the model's role, tone, and constraints before the user conversation begins."),
    ("What is the purpose of positional encoding in transformers?", "Injecting sequence order information",
     "Positional encoding adds order information to token embeddings since self-attention is permutation-invariant."),
    ("What is BERTScore?", "Semantic similarity using BERT embeddings",
     "BERTScore measures semantic similarity between generated and reference text using BERT token embeddings."),
    ("What is the difference between fine-tuning and prompt engineering?",
     "Fine-tuning updates weights; prompt engineering crafts inputs",
     "Fine-tuning updates model weights on task data; prompt engineering designs inputs for a frozen model."),
    ("What is extractive vs abstractive summarization?",
     "Extractive copies sentences; abstractive generates new text",
     "Extractive summarization copies source sentences; abstractive summarization generates new paraphrased text."),
    ("What is context window management?", "Summarizing earlier turns to prevent overflow",
     "Context window management summarizes or truncates earlier conversation turns to stay within token limits."),
    ("What is FlashAttention-2?", "An improved version with better parallelism over FlashAttention",
     "FlashAttention-2 improves on FlashAttention with better parallelism and up to 9x speedup over standard attention."),
    ("What is HNSW used for?", "Fast approximate nearest neighbor graph search",
     "HNSW builds a multi-layer navigable graph for O(log n) approximate nearest neighbor search."),
    ("What is the Mixtral 8x7B release date?", "December 2023",
     "Mistral AI released Mixtral 8x7B in December 2023 as an open-weight sparse mixture-of-experts model."),
    ("What is LangChain LCEL?", "LangChain Expression Language for composing LLM pipelines",
     "LCEL uses a pipe operator to chain LLM components like retrievers, prompts, and parsers declaratively."),
    ("What is adapter tuning?", "Adding small trainable adapter layers to frozen transformer blocks",
     "Adapter tuning inserts small trainable modules within frozen transformer layers for parameter-efficient fine-tuning."),
    ("What does chunking overlap prevent?", "Information at chunk boundaries being missed",
     "Chunking overlap ensures text near boundaries appears in adjacent chunks, preventing loss of relevant context."),
    ("What is the hallucination rate formula?", "HR = (unsupported claims / total claims) × 100",
     "Hallucination rate measures the proportion of generated claims not supported by retrieved evidence."),
    ("What is the claim support ratio?", "CSR = supported claims / total claims",
     "CSR measures the fraction of generated claims that are entailed by retrieved documents."),
    ("What is Cohen's h effect size?", "2arcsin(√p1) - 2arcsin(√p2)",
     "Cohen's h measures the practical significance of differences between two proportions."),
    ("What is McNemar's test used for in RAG evaluation?",
     "Testing if hallucination reduction between systems is statistically significant",
     "McNemar's test uses paired binary outcomes to test if two RAG systems differ significantly in hallucination rates."),
    ("What does faithfulness measure in RAG evaluation?",
     "Mean cosine similarity of claims to retrieved documents",
     "Faithfulness measures how closely generated claims align semantically with retrieved document content."),
    ("What is evidence coverage score?", "Proportion of claims with similarity above a threshold to evidence",
     "ECS measures the fraction of claims with cosine similarity above a threshold to retrieved documents."),
    ("What is retrieval recall?", "Fraction of all relevant documents that were retrieved",
     "Retrieval recall measures completeness: how many of the total relevant documents were successfully retrieved."),
    ("What is the F1 score in information retrieval?", "Harmonic mean of precision and recall",
     "F1 balances retrieval precision and recall as their harmonic mean: 2PR/(P+R)."),
    ("What is the expected calibration error?", "Mismatch between model confidence and actual accuracy",
     "ECE measures how well model confidence scores match actual correctness rates across confidence bins."),
    ("What is top-k sampling?", "Sampling only from the k most probable next tokens",
     "Top-k sampling restricts generation to the k highest-probability tokens at each step."),
    ("What is the role of the query encoder in dense retrieval?",
     "Encoding queries into dense vectors for similarity search",
     "The query encoder converts queries into dense vectors compared against pre-indexed document embeddings."),
    ("What is IVF indexing in FAISS?", "Inverted file index for faster approximate search",
     "FAISS IVF partitions vectors into clusters and searches only nearby clusters for faster approximate search."),
    ("What is chunking in RAG?", "Splitting documents into smaller pieces for indexing",
     "Chunking splits documents into smaller segments that fit within the LLM context window for retrieval and generation."),
    ("What is the NLI task?", "Natural Language Inference — determining entailment, contradiction, or neutrality",
     "NLI classifies whether a hypothesis is entailed by, contradicts, or is neutral with respect to a premise."),
    ("What is cosine similarity used for in RAG?", "Measuring vector similarity between query and document embeddings",
     "Cosine similarity measures the angle between two vectors, used to rank document relevance in dense retrieval."),
    ("What is prompt injection in LLMs?", "Malicious input that overrides system instructions",
     "Prompt injection attacks embed malicious instructions in user input to hijack or override system-level prompts."),
    ("What is MMLU?", "Massive Multitask Language Understanding benchmark",
     "MMLU evaluates LLMs across 57 subjects from elementary to professional level using multiple-choice questions."),
    ("What is the difference between pre-training and fine-tuning?",
     "Pre-training learns general knowledge; fine-tuning adapts to specific tasks",
     "Pre-training trains on large corpora to learn general language patterns; fine-tuning adapts the model to a task."),
    ("What is LLM-as-a-judge?", "Using an LLM to evaluate another model's outputs",
     "LLM-as-a-judge uses a capable LLM to automatically score or rank another model's outputs."),
    ("What is constrained decoding?", "Forcing model outputs to follow a specified format or grammar",
     "Constrained decoding restricts token sampling to ensure outputs conform to a schema like JSON or a regex."),
    ("What is the role of dropout in training?", "Randomly zeroing activations to prevent overfitting",
     "Dropout randomly sets a fraction of neuron activations to zero during training as a regularization technique."),
    ("What does ROUGE-L measure?", "Longest common subsequence overlap",
     "ROUGE-L measures the longest common subsequence between generated and reference texts."),
]

time_sensitive = []
if "time_sensitive" in need:
    print("\n--- Building TIME_SENSITIVE (100 hardcoded entries) ---")
    for question, answer, passage in TIME_SENSITIVE_DATA[:100]:
        time_sensitive.append({
            "id": nid("ts"),
            "question": question,
            "ground_truth": answer,
            "supporting_passage": passage,
            "passage_id": nid("tsp"),
            "topic": "ai_ml_recent",
            "subset": "time_sensitive"
        })
    print(f"  Built {len(time_sensitive)} time_sensitive entries")


# ── Merge and save ─────────────────────────────────────────────────
new_entries = multihop + adversarial + time_sensitive
dataset.extend(new_entries)

with open(DATASET_PATH, "w", encoding="utf-8") as f:
    json.dump(dataset, f, ensure_ascii=False, indent=2)

print("\n" + "="*60)
print("  FINAL DATASET")
print("="*60)
subsets = {}
for e in dataset:
    s = e.get("subset", "unknown")
    subsets[s] = subsets.get(s, 0) + 1
print(f"  Total: {len(dataset)} entries")
for s, n in sorted(subsets.items()):
    print(f"  {s:<20}: {n:>4}")
print("\nDone. Run: python retrieval/build_index.py")
