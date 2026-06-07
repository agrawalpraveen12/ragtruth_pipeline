"""
scripts/add_subsets.py
Adds 3 missing subsets to the dataset using Groq only:
  - multihop     (200 entries)
  - adversarial  (200 entries)
  - time_sensitive (100 entries — hardcoded, no API calls)

Run from hallu_rag/ root:
    python scripts/add_subsets.py
"""

import os, sys, json, time, re
sys.path.insert(0, ".")

from groq import Groq
from dotenv import load_dotenv
load_dotenv()

DATASET_PATH = "data/hallurag_eval_v2/full_dataset.json"
client       = Groq(api_key=os.getenv("GROQ_API_KEY"))
MAX_RETRIES  = 5


def ask_groq(prompt, max_tokens=500):
    for attempt in range(MAX_RETRIES):
        try:
            r = client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=0.7
            )
            return r.choices[0].message.content.strip()
        except Exception as e:
            err = str(e).lower()
            if any(x in err for x in ["rate", "429", "limit", "too many"]):
                print(f"    Rate limit — waiting 60s (attempt {attempt+1})")
                time.sleep(60)
            else:
                print(f"    Error: {e}")
                return None
    return None


def parse_json_safe(text):
    if not text:
        return None
    # Extract JSON object from response
    match = re.search(r'\{.*\}', text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group())
    except Exception:
        return None


# ── Load existing dataset ──────────────────────────────────────────
print("\n" + "="*60)
print("  ADDING MISSING SUBSETS")
print("="*60)

with open(DATASET_PATH, encoding="utf-8") as f:
    dataset = json.load(f)

existing_ids = {e["id"] for e in dataset}
existing_subsets = {}
for e in dataset:
    s = e.get("subset", "unknown")
    existing_subsets[s] = existing_subsets.get(s, 0) + 1

print(f"\nExisting dataset: {len(dataset)} entries")
for s, n in existing_subsets.items():
    print(f"  {s}: {n}")

# Determine next ID number
max_id_num = 0
for e in dataset:
    m = re.search(r'(\d+)$', e.get("id", ""))
    if m:
        max_id_num = max(max_id_num, int(m.group(1)))

id_counter = [max_id_num + 1]

def next_id(prefix="entry"):
    val = f"{prefix}_{id_counter[0]:05d}"
    id_counter[0] += 1
    return val


# ══════════════════════════════════════════════════════════════════
# MULTIHOP — 200 entries
# ══════════════════════════════════════════════════════════════════
print("\n--- Generating MULTIHOP (200 entries) ---")

MULTIHOP_TOPICS = [
    "gradient descent and learning rate", "neural networks and backpropagation",
    "LSTM and vanishing gradient", "attention mechanism and transformers",
    "BERT and fine-tuning", "GPT and autoregressive generation",
    "dropout and regularization", "batch normalization and training stability",
    "convolutional networks and pooling", "transfer learning and domain adaptation",
    "word embeddings and semantic similarity", "TF-IDF and information retrieval",
    "PCA and dimensionality reduction", "k-means and cluster centroids",
    "random forests and decision trees", "SVM and kernel trick",
    "cross-entropy loss and softmax", "Adam optimizer and momentum",
    "tokenization and vocabulary", "embedding layers and lookups",
    "retrieval-augmented generation and vector search",
    "FAISS and approximate nearest neighbor",
    "LoRA and parameter-efficient fine-tuning",
    "quantization and model compression",
    "beam search and greedy decoding",
]

multihop_entries = []
target = 200
attempts_left = target * 3

while len(multihop_entries) < target and attempts_left > 0:
    import random
    topic = random.choice(MULTIHOP_TOPICS)
    attempts_left -= 1

    prompt = f"""Generate a multi-hop AI/Data Science question about: {topic}
The question must require knowing TWO separate facts to answer.
Output ONLY valid JSON (no markdown, no explanation):
{{"question":"<question requiring 2 facts>","answer":"<short answer>","passage1":"<fact 1, 2-3 sentences>","passage2":"<fact 2, 2-3 sentences>","topic":"{topic}"}}"""

    raw = ask_groq(prompt, max_tokens=400)
    parsed = parse_json_safe(raw)
    if not parsed:
        continue
    if not all(k in parsed for k in ["question", "answer", "passage1", "passage2"]):
        continue

    entry_id = next_id("mh")
    passage  = parsed["passage1"].strip() + " " + parsed["passage2"].strip()
    multihop_entries.append({
        "id":                entry_id,
        "question":          parsed["question"].strip(),
        "ground_truth":      parsed["answer"].strip(),
        "supporting_passage": passage,
        "passage_id":        entry_id,
        "topic":             parsed.get("topic", topic),
        "subset":            "multihop"
    })

    if len(multihop_entries) % 20 == 0:
        print(f"  Generated {len(multihop_entries)}/{target} multihop entries")

print(f"  Multihop: {len(multihop_entries)} entries generated")


# ══════════════════════════════════════════════════════════════════
# ADVERSARIAL — 200 entries
# ══════════════════════════════════════════════════════════════════
print("\n--- Generating ADVERSARIAL (200 entries) ---")

ADVERSARIAL_TOPICS = [
    "backpropagation algorithm", "sigmoid activation function",
    "relu vs leaky relu", "dropout rate effects", "learning rate schedules",
    "weight initialization methods", "batch size effects on training",
    "recurrent neural networks", "long short-term memory gates",
    "self-attention mechanism", "positional encoding in transformers",
    "masked language modeling", "causal language modeling",
    "top-k sampling decoding", "temperature in language models",
    "cosine similarity vs euclidean distance", "TF-IDF weighting scheme",
    "BM25 retrieval algorithm", "dense retrieval methods",
    "cross-encoder vs bi-encoder", "semantic search",
    "vector database indexing", "approximate nearest neighbor search",
    "knowledge distillation", "model pruning techniques",
]

adversarial_entries = []
target = 200
attempts_left = target * 3

while len(adversarial_entries) < target and attempts_left > 0:
    topic = random.choice(ADVERSARIAL_TOPICS)
    attempts_left -= 1

    prompt = f"""Generate an adversarial AI/Data Science QA pair about: {topic}
Write a supporting passage that contains ONE subtle factual error (wrong number, wrong name, or swapped concept).
Output ONLY valid JSON (no markdown, no explanation):
{{"question":"<factual question>","correct_answer":"<correct short answer>","adversarial_passage":"<passage with 1 subtle error>","topic":"{topic}"}}"""

    raw = ask_groq(prompt, max_tokens=400)
    parsed = parse_json_safe(raw)
    if not parsed:
        continue
    if not all(k in parsed for k in ["question", "correct_answer", "adversarial_passage"]):
        continue

    entry_id = next_id("adv")
    adversarial_entries.append({
        "id":                entry_id,
        "question":          parsed["question"].strip(),
        "ground_truth":      parsed["correct_answer"].strip(),
        "supporting_passage": parsed["adversarial_passage"].strip(),
        "passage_id":        entry_id,
        "topic":             parsed.get("topic", topic),
        "subset":            "adversarial"
    })

    if len(adversarial_entries) % 20 == 0:
        print(f"  Generated {len(adversarial_entries)}/{target} adversarial entries")

print(f"  Adversarial: {len(adversarial_entries)} entries generated")


# ══════════════════════════════════════════════════════════════════
# TIME_SENSITIVE — 100 entries (hardcoded, no API calls)
# ══════════════════════════════════════════════════════════════════
print("\n--- Building TIME_SENSITIVE (100 hardcoded entries) ---")

TIME_SENSITIVE_DATA = [
    ("What model did Meta release in July 2023 with 7B, 13B, and 70B variants?",
     "LLaMA 2",
     "Meta released LLaMA 2 in July 2023, offering open-source large language models with 7B, 13B, and 70B parameter variants. LLaMA 2 was released in partnership with Microsoft and was made available for commercial use. The models outperformed many open-source alternatives on various benchmarks at the time of release."),
    ("What is the context window of GPT-4 Turbo released in late 2023?",
     "128,000 tokens",
     "GPT-4 Turbo, released by OpenAI in late 2023, features a 128,000 token context window, significantly larger than the original GPT-4. This allows the model to process and reason over much longer documents in a single request. GPT-4 Turbo also has a knowledge cutoff of April 2023."),
    ("Which Anthropic model family was released in March 2024 with Haiku, Sonnet, and Opus tiers?",
     "Claude 3",
     "Anthropic released the Claude 3 model family in March 2024, comprising three tiers: Claude 3 Haiku (fastest), Claude 3 Sonnet (balanced), and Claude 3 Opus (most capable). Claude 3 Opus achieved top scores on multiple benchmarks, outperforming GPT-4 on several tasks. This release marked a significant improvement in Anthropic's model capabilities."),
    ("How many parameters does the Mistral 7B model have?",
     "7 billion",
     "Mistral 7B is a large language model with 7 billion parameters, released by Mistral AI in September 2023. Despite its relatively small size, Mistral 7B outperforms LLaMA 2 13B on most benchmarks and LLaMA 1 34B on many tasks. It uses grouped-query attention and sliding window attention for efficiency."),
    ("What is Google's multimodal model released in December 2023?",
     "Gemini",
     "Google released Gemini in December 2023, a multimodal large language model available in three sizes: Ultra, Pro, and Nano. Gemini Pro was integrated into Google Bard and later Google Gemini. The model was designed to natively understand and process text, images, audio, and video."),
    ("What technique allows fine-tuning LLMs by training only low-rank matrices?",
     "LoRA (Low-Rank Adaptation)",
     "LoRA (Low-Rank Adaptation) is a parameter-efficient fine-tuning technique that trains only small low-rank decomposition matrices instead of all model weights. By inserting trainable rank decomposition matrices into transformer layers, LoRA reduces the number of trainable parameters by up to 10,000 times. This makes fine-tuning large models feasible on consumer hardware."),
    ("What does QLoRA combine to enable fine-tuning of large models on consumer GPUs?",
     "4-bit quantization and LoRA",
     "QLoRA combines 4-bit quantization with LoRA (Low-Rank Adaptation) to enable fine-tuning of large language models on consumer-grade GPUs. Introduced by Dettmers et al. in 2023, QLoRA reduces memory requirements by quantizing the base model to 4-bit precision while keeping LoRA adapters in higher precision. This allows fine-tuning 65B parameter models on a single 48GB GPU."),
    ("What tool enables running LLMs locally using quantized models in GGUF format?",
     "llama.cpp",
     "llama.cpp is an open-source inference library by Georgi Gerganov that enables running large language models locally using CPU and GPU. It uses GGUF (GPT-Generated Unified Format) quantized models to reduce memory requirements. llama.cpp supports multiple quantization levels (Q4, Q5, Q8) and can run models like LLaMA, Mistral, and Falcon on consumer hardware."),
    ("What application allows running open-source LLMs locally with a simple interface?",
     "Ollama",
     "Ollama is an open-source tool that simplifies running large language models locally on macOS, Linux, and Windows. It provides a simple command-line interface and REST API for downloading and running models like LLaMA 2, Mistral, and Code Llama. Ollama manages model files and provides GPU acceleration automatically."),
    ("What OpenAI feature allows developers to define functions that the model can call?",
     "Function calling",
     "OpenAI's function calling feature, introduced in June 2023, allows developers to define JSON schemas for functions that GPT-4 and GPT-3.5-turbo can call. The model outputs structured JSON with the function name and arguments rather than free text. This enables reliable extraction of structured data and integration with external tools and APIs."),
    ("What is Anthropic's technique for training AI models to be helpful and harmless?",
     "Constitutional AI (CAI)",
     "Constitutional AI (CAI) is Anthropic's training technique that uses a set of principles (a 'constitution') to guide model behavior. The model first generates responses, then critiques and revises them based on constitutional principles through a process called RLAIF (Reinforcement Learning from AI Feedback). CAI reduces reliance on human feedback for harmlessness training."),
    ("What vector database was developed by Weaviate and uses HNSW indexing?",
     "Weaviate",
     "Weaviate is an open-source vector database that uses HNSW (Hierarchical Navigable Small World) indexing for efficient approximate nearest neighbor search. It supports multiple vectorization modules and can store both vectors and structured data together. Weaviate provides a GraphQL API and supports hybrid search combining vector and keyword search."),
    ("What framework by LangChain allows building pipelines of LLM calls?",
     "LangChain Expression Language (LCEL)",
     "LangChain Expression Language (LCEL) is a declarative framework for composing LLM chains and pipelines in Python. It uses a pipe operator syntax to chain together components like retrievers, prompts, models, and output parsers. LCEL supports streaming, async execution, and batch processing natively."),
    ("What is the name of the attention mechanism that reduces memory from O(n²) to O(n)?",
     "FlashAttention",
     "FlashAttention is an IO-aware exact attention algorithm that computes attention in O(n) memory instead of O(n²) by processing attention in tiles that fit in GPU SRAM. Introduced by Dao et al. in 2022, FlashAttention achieves 2-4x faster training than standard attention while being mathematically equivalent. FlashAttention-2 further improved efficiency with better parallelism."),
    ("What technique segments long documents into overlapping chunks for RAG systems?",
     "Chunking with overlap",
     "Chunking with overlap is a text preprocessing technique used in RAG systems where documents are split into fixed-size segments with a specified overlap between consecutive chunks. The overlap ensures that information near chunk boundaries is not lost and appears in adjacent chunks. Common chunk sizes range from 256 to 1024 tokens with 10-20% overlap."),
    ("What is the primary metric used to evaluate retrieval quality in RAG systems?",
     "Mean Reciprocal Rank (MRR)",
     "Mean Reciprocal Rank (MRR) is a metric that evaluates retrieval quality by measuring how high the first relevant document appears in a ranked list. MRR is calculated as the mean of reciprocal ranks across all queries: MRR = (1/|Q|) * Σ(1/rank_i). Higher MRR indicates that relevant documents appear earlier in retrieval results."),
    ("What does RAGAS stand for in RAG evaluation frameworks?",
     "Retrieval Augmented Generation Assessment",
     "RAGAS (Retrieval Augmented Generation Assessment) is an open-source framework for evaluating RAG pipelines without requiring ground truth labels. It measures four metrics: faithfulness (factual consistency), answer relevance, context precision, and context recall. RAGAS uses LLM-as-a-judge to compute these metrics automatically."),
    ("What embedding model from Sentence Transformers is commonly used for semantic search?",
     "all-MiniLM-L6-v2",
     "The all-MiniLM-L6-v2 model from Sentence Transformers is a widely used embedding model for semantic search and similarity tasks. It produces 384-dimensional embeddings and is fine-tuned on over 1 billion sentence pairs. The model balances speed and quality, making it popular for RAG systems and semantic search applications."),
    ("What cross-encoder model is commonly used for reranking in RAG pipelines?",
     "ms-marco-MiniLM-L-6-v2",
     "The cross-encoder/ms-marco-MiniLM-L-6-v2 model is a popular reranking model fine-tuned on the MS MARCO passage ranking dataset. Unlike bi-encoders, cross-encoders jointly encode query and passage pairs to produce relevance scores. This makes them more accurate but slower than bi-encoders, suitable for reranking a small set of retrieved candidates."),
    ("What library provides GPU-accelerated similarity search for dense vectors?",
     "FAISS",
     "FAISS (Facebook AI Similarity Search) is an open-source library developed by Meta for efficient similarity search and clustering of dense vectors. It supports both exact and approximate nearest neighbor search with various index types including Flat, IVF, and HNSW. FAISS can leverage GPU acceleration for billion-scale vector search."),
    ("What is the maximum context length of LLaMA 2 models?",
     "4,096 tokens",
     "LLaMA 2 models support a maximum context length of 4,096 tokens, doubling the 2,048 token limit of the original LLaMA. This was achieved through extended training with longer sequences. The 4K context window allows LLaMA 2 to process longer documents compared to its predecessor."),
    ("What technique does Mixtral 8x7B use to achieve efficiency with 47B total parameters?",
     "Mixture of Experts (MoE)",
     "Mixtral 8x7B uses Mixture of Experts (MoE) architecture with 8 expert feed-forward networks, activating only 2 experts per token during inference. Despite having 47B total parameters, only 13B parameters are active per forward pass, making it as fast as a 13B dense model. Mixtral 8x7B was released by Mistral AI in December 2023."),
    ("What is the name of OpenAI's embedding model released in 2024 for high-dimensional similarity search?",
     "text-embedding-3-large",
     "OpenAI released text-embedding-3-large in January 2024, offering embeddings with up to 3,072 dimensions for high-quality semantic similarity search. It supports variable-length embeddings through a novel shortening technique that maintains quality at lower dimensions. The model significantly outperforms the previous text-embedding-ada-002 model."),
    ("What fine-tuning technique introduced by Microsoft uses adapter layers within transformer blocks?",
     "Adapter tuning",
     "Adapter tuning, popularized by research from Microsoft and others, inserts small trainable adapter layers within frozen transformer blocks for parameter-efficient fine-tuning. These adapters typically consist of a down-projection, nonlinearity, and up-projection with a residual connection. Only the adapter parameters are trained, leaving the original model weights unchanged."),
    ("What evaluation benchmark measures LLM performance on reasoning, coding, and knowledge tasks?",
     "MMLU (Massive Multitask Language Understanding)",
     "MMLU (Massive Multitask Language Understanding) is a benchmark that evaluates LLMs across 57 subjects including mathematics, science, law, and humanities. It consists of multiple-choice questions from elementary to professional level, testing both world knowledge and reasoning ability. MMLU has become a standard benchmark for comparing the general capabilities of large language models."),
    ("What technique prevents LLM context overflow by summarizing earlier conversation turns?",
     "Context window management / conversation summarization",
     "Context window management techniques prevent LLM context overflow by summarizing or compressing earlier conversation turns when the context approaches the model's maximum token limit. Approaches include sliding window truncation, recursive summarization using the LLM itself, and selective retention of important turns. LangChain's ConversationSummaryMemory implements this pattern."),
    ("What method does HNSW use to enable fast approximate nearest neighbor search?",
     "Hierarchical graph with navigable small world properties",
     "HNSW (Hierarchical Navigable Small World) builds a multi-layer graph where each node connects to its nearest neighbors at different scales. During search, the algorithm enters at the top layer with few long-range connections and greedily navigates to the query's neighborhood, then descends to denser lower layers. This achieves O(log n) search complexity with high recall rates."),
    ("What is the purpose of the system prompt in instruction-tuned LLMs?",
     "To set the model's behavior, persona, and constraints",
     "The system prompt in instruction-tuned LLMs sets the model's behavior, persona, tone, and constraints before the conversation begins. It is processed separately from user messages and given higher priority by the model during generation. System prompts are used to implement guardrails, define the assistant's role, and provide contextual instructions."),
    ("What does RAG stand for in the context of language model systems?",
     "Retrieval-Augmented Generation",
     "Retrieval-Augmented Generation (RAG) is a framework that enhances language model responses by retrieving relevant documents from an external knowledge base before generating an answer. Introduced by Lewis et al. in 2020, RAG combines dense retrieval with sequence-to-sequence generation. RAG reduces hallucinations by grounding model outputs in retrieved evidence."),
    ("What is the BM25 scoring formula primarily used for in information retrieval?",
     "Ranking documents by term frequency and inverse document frequency",
     "BM25 (Best Match 25) is a probabilistic ranking function used in information retrieval to score documents based on query term frequency and inverse document frequency. It improves on TF-IDF by normalizing for document length and applying saturation to term frequency. BM25 is the default ranking function in Elasticsearch and is widely used as a strong baseline for keyword-based retrieval."),
    ("What quantization format replaced GGML for llama.cpp in August 2023?",
     "GGUF",
     "GGUF (GPT-Generated Unified Format) replaced the older GGML format for llama.cpp in August 2023. GGUF provides better extensibility, metadata storage, and compatibility across different model architectures. It supports various quantization levels and stores model metadata, tokenizer information, and architecture details in a single file."),
    ("What technique splits a query into multiple sub-questions for complex RAG retrieval?",
     "Query decomposition",
     "Query decomposition is a RAG technique that breaks complex questions into simpler sub-questions, retrieves documents for each sub-question separately, and combines the results. This improves retrieval coverage for multi-hop questions that require synthesizing information from multiple sources. LangChain implements this as Multi-Query Retriever."),
    ("What is the name of the scoring metric that measures overlap between generated and reference text?",
     "ROUGE (Recall-Oriented Understudy for Gisting Evaluation)",
     "ROUGE (Recall-Oriented Understudy for Gisting Evaluation) is a set of metrics for evaluating automatic summarization and text generation by measuring n-gram overlap between generated and reference texts. ROUGE-N measures n-gram recall and precision, while ROUGE-L measures the longest common subsequence. ROUGE-1 and ROUGE-L are most commonly reported in NLP research."),
    ("What does the faithfulness metric in RAGAS measure?",
     "Whether generated claims are supported by retrieved context",
     "The faithfulness metric in RAGAS measures the proportion of claims in the generated answer that are factually consistent with the retrieved context documents. Each statement in the answer is verified against the context, and faithfulness is computed as the ratio of supported statements to total statements. A higher faithfulness score indicates fewer hallucinations."),
    ("What is the purpose of reranking in a RAG pipeline?",
     "To reorder initially retrieved documents by relevance to improve final answer quality",
     "Reranking in a RAG pipeline takes an initial set of retrieved candidate documents and reorders them by relevance to the query using a more accurate but slower model. Cross-encoders are commonly used as rerankers because they jointly process query-document pairs for more accurate relevance scoring than bi-encoders. Reranking improves the quality of the top-k documents passed to the generator."),
    ("What neural network architecture introduced the concept of self-attention?",
     "Transformer",
     "The Transformer architecture, introduced by Vaswani et al. in the 2017 paper 'Attention Is All You Need', replaced recurrent networks with self-attention mechanisms. Self-attention allows each position in a sequence to attend to all other positions simultaneously, enabling parallelization during training. The Transformer became the foundation for models like BERT, GPT, T5, and all modern large language models."),
    ("What is the difference between encoder-only and decoder-only transformer models?",
     "Encoder-only uses bidirectional attention; decoder-only uses causal attention",
     "Encoder-only transformers (like BERT) use bidirectional self-attention where each token can attend to all other tokens, making them suitable for understanding tasks. Decoder-only transformers (like GPT) use causal attention where each token can only attend to previous tokens, enabling autoregressive text generation. Encoder-decoder models (like T5) combine both for sequence-to-sequence tasks."),
    ("What does 'temperature' control in LLM text generation?",
     "The randomness/diversity of generated tokens",
     "Temperature in LLM text generation controls the randomness of token sampling by scaling the logits before softmax. Lower temperatures (< 1.0) make the distribution more peaked, producing more deterministic and focused outputs. Higher temperatures (> 1.0) flatten the distribution, increasing diversity and creativity but also the risk of incoherent outputs."),
    ("What is the purpose of a vector store in a RAG system?",
     "To store and efficiently search dense embeddings of document chunks",
     "A vector store in a RAG system stores dense vector embeddings of document chunks and provides efficient similarity search to retrieve the most relevant chunks for a query. Vector stores use indexing structures like HNSW or IVF to enable fast approximate nearest neighbor search over millions of vectors. Examples include FAISS, Chroma, Pinecone, and Weaviate."),
    ("What is Perplexity in language model evaluation?",
     "A measure of how well a probability model predicts a sample",
     "Perplexity measures how well a language model predicts a text sample, defined as the exponentiated average negative log-likelihood per token. Lower perplexity indicates the model assigns higher probability to the test sequence and better predicts it. Perplexity is commonly used to compare language models on the same test set."),
    ("What is the Needle in a Haystack test for LLMs?",
     "A test of long-context retrieval accuracy",
     "The Needle in a Haystack test evaluates an LLM's ability to retrieve specific information ('the needle') embedded at various positions within long documents ('the haystack'). It measures long-context retrieval accuracy by varying both the position of the target information and the total document length. Models often perform poorly on information buried in the middle of very long contexts."),
    ("What is the purpose of the KV-cache in transformer inference?",
     "To cache key-value attention states and avoid recomputation",
     "The KV-cache (Key-Value cache) stores the key and value matrices computed during previous forward passes to avoid recomputing them for tokens already processed. During autoregressive generation, each new token only needs to compute attention against cached keys and values from previous steps. The KV-cache enables efficient sequential generation but requires memory proportional to sequence length times batch size."),
    ("What is speculative decoding in LLM inference?",
     "Using a smaller draft model to propose tokens verified by the larger model",
     "Speculative decoding uses a small draft model to quickly propose multiple candidate tokens, which are then verified in parallel by the larger target model. If the target model accepts the draft tokens, they are all appended to the sequence at once, increasing throughput. This technique can achieve 2-3x speedup for large models without changing output distribution."),
    ("What is the BLEU score used to evaluate in NLP?",
     "Machine translation quality by measuring n-gram precision",
     "BLEU (Bilingual Evaluation Understudy) measures machine translation quality by computing the geometric mean of n-gram precision scores between generated and reference translations, with a brevity penalty for short outputs. BLEU scores range from 0 to 1, with higher scores indicating closer match to human reference translations. Despite limitations, BLEU remains widely used for comparing translation systems."),
    ("What is chain-of-thought prompting?",
     "A technique that encourages LLMs to reason step-by-step before giving a final answer",
     "Chain-of-thought prompting encourages LLMs to generate intermediate reasoning steps before producing a final answer, improving performance on complex reasoning tasks. Introduced by Wei et al. in 2022, it can be elicited with few-shot examples of step-by-step reasoning or with zero-shot prompts like 'Let's think step by step.' Chain-of-thought significantly improves performance on arithmetic, logical, and multi-step reasoning tasks."),
    ("What is the purpose of the [CLS] token in BERT?",
     "To represent the entire sequence for classification tasks",
     "The [CLS] (classification) token is a special token prepended to every BERT input sequence whose final hidden state represents the entire sequence for classification tasks. During fine-tuning, a classification head is added on top of the [CLS] token representation. BERT learns to encode the global sequence representation in this token through pre-training on NSP (Next Sentence Prediction)."),
    ("What does 'few-shot learning' mean in the context of LLMs?",
     "Providing a small number of examples in the prompt to guide model behavior",
     "Few-shot learning in LLMs refers to providing a small number of input-output examples within the prompt to guide the model's behavior without updating model weights. This in-context learning capability emerges in large models and allows them to adapt to new tasks with 1-10 examples. Few-shot prompting is contrasted with zero-shot (no examples) and fine-tuning (weight updates)."),
    ("What is instruction tuning in LLMs?",
     "Fine-tuning a model on diverse instruction-response pairs to improve task generalization",
     "Instruction tuning fine-tunes a pre-trained language model on a diverse collection of tasks formatted as natural language instructions with corresponding responses. This improves the model's ability to follow human instructions and generalize to unseen tasks. Key instruction-tuned models include InstructGPT, FLAN-T5, and Alpaca."),
    ("What is reinforcement learning from human feedback (RLHF)?",
     "A training method using human preferences to align LLM behavior",
     "Reinforcement Learning from Human Feedback (RLHF) trains LLMs using a reward model trained on human preference data. First, human annotators rank model outputs by quality. Then a reward model is trained to predict these preferences. Finally, the LLM is fine-tuned using PPO to maximize the reward model's score. RLHF is used to align models like ChatGPT and Claude with human values."),
    ("What is the difference between top-k and top-p (nucleus) sampling?",
     "Top-k samples from k most likely tokens; top-p samples from smallest set exceeding probability p",
     "Top-k sampling restricts generation to the k most probable next tokens at each step, discarding all others before sampling. Top-p (nucleus) sampling instead selects the smallest set of tokens whose cumulative probability exceeds threshold p, resulting in a dynamic vocabulary size. Top-p is generally preferred as it adapts to the model's confidence — using fewer tokens when confident and more when uncertain."),
    ("What is the purpose of beam search in text generation?",
     "To find higher-probability sequences by maintaining multiple candidate sequences",
     "Beam search maintains multiple candidate sequences (beams) simultaneously during generation, expanding each beam at every step and keeping only the top-k most probable continuations. It finds more probable sequences than greedy decoding but is less diverse than sampling. Beam size of 4-8 is common in machine translation; larger beams improve quality but increase computation."),
    ("What are hallucinations in LLMs?",
     "Factually incorrect or fabricated information generated by the model",
     "Hallucinations in LLMs are outputs that contain factually incorrect, fabricated, or inconsistent information not grounded in the model's training data or provided context. They arise because LLMs learn to generate plausible-sounding text rather than verifying factual accuracy. Hallucinations are a major concern for high-stakes applications and are the primary challenge addressed by RAG systems."),
    ("What is the difference between retrieval precision and retrieval recall?",
     "Precision measures relevant retrieved docs; recall measures retrieved relevant docs out of all relevant docs",
     "Retrieval precision measures what fraction of retrieved documents are relevant to the query (relevant retrieved / total retrieved). Retrieval recall measures what fraction of all relevant documents were retrieved (relevant retrieved / total relevant). High precision means few irrelevant documents are retrieved; high recall means few relevant documents are missed. F1 score balances both metrics."),
    ("What is semantic chunking in RAG preprocessing?",
     "Splitting documents at semantic boundaries rather than fixed token counts",
     "Semantic chunking splits documents at natural semantic boundaries (paragraph breaks, topic changes) rather than fixed token counts, preserving coherent units of meaning. This contrasts with fixed-size chunking which may split mid-sentence or mid-topic. Semantic chunking typically improves retrieval relevance by ensuring each chunk represents a complete thought or topic."),
    ("What is the role of the query encoder in dense retrieval?",
     "To encode queries into dense vectors for similarity search against document embeddings",
     "In dense retrieval, the query encoder converts input queries into dense vector representations using a neural network (typically a fine-tuned transformer). These query vectors are compared against pre-computed document embeddings using cosine similarity or dot product to retrieve the most relevant passages. Bi-encoder architectures encode queries and documents independently, enabling efficient offline indexing."),
    ("What is the parent document retriever pattern in RAG?",
     "Retrieving small chunks but returning their larger parent documents for context",
     "The parent document retriever pattern retrieves small, precise chunks for relevance matching but returns their larger parent documents as context to the LLM. Small chunks are better for matching specific queries while larger parent chunks provide more complete context for generation. This balances retrieval precision with generation context richness."),
    ("What is contextual compression in RAG?",
     "Extracting only relevant portions of retrieved documents before passing to LLM",
     "Contextual compression in RAG extracts only the relevant portions of retrieved documents before passing them to the LLM, reducing noise and token usage. A compression model (which can be an LLM or a simpler extractor) identifies sentences or passages most relevant to the query. This improves answer quality and reduces costs when retrieved documents are long."),
    ("What is the LLM-as-a-judge evaluation methodology?",
     "Using an LLM to evaluate the quality of another LLM's outputs",
     "LLM-as-a-judge uses a capable LLM (typically GPT-4 or Claude) to evaluate the quality of outputs from another model or pipeline without requiring human annotation. The judge LLM receives the question, reference answer (optional), and model output, then scores or ranks the output. This methodology is used in RAGAS, MT-Bench, and other automated evaluation frameworks."),
    ("What is multi-query retrieval in RAG?",
     "Generating multiple query variants and combining their retrieved results",
     "Multi-query retrieval generates multiple paraphrased or decomposed versions of the original query, retrieves documents for each variant, and combines the results to improve recall. This addresses the limitation that a single query formulation may miss relevant documents that use different terminology. LangChain's MultiQueryRetriever implements this by using an LLM to generate query variants."),
    ("What is the difference between sparse and dense retrieval?",
     "Sparse uses term-matching (BM25/TF-IDF); dense uses neural embeddings",
     "Sparse retrieval methods like BM25 and TF-IDF represent documents and queries as high-dimensional sparse vectors where each dimension corresponds to a vocabulary term, matching based on exact or weighted term overlap. Dense retrieval methods encode documents and queries as low-dimensional dense vectors using neural networks, enabling semantic matching beyond exact keywords. Hybrid search combines both approaches for improved retrieval."),
    ("What is the purpose of document reranking vs initial retrieval?",
     "Reranking applies a more accurate model to a smaller candidate set for better precision",
     "Initial retrieval (first-stage) quickly retrieves a large candidate set from the full corpus using efficient methods like BM25 or bi-encoder ANN search. Reranking (second-stage) then applies a more accurate but slower cross-encoder model to rescore only the retrieved candidates, improving precision for the top results passed to the generator. The two-stage approach balances speed and accuracy."),
    ("What is the Hypothetical Document Embedding (HyDE) technique?",
     "Generating a hypothetical answer to use as the retrieval query embedding",
     "HyDE (Hypothetical Document Embedding) improves retrieval by first generating a hypothetical answer to the query using an LLM, then using the embedding of that hypothetical answer as the search query instead of the original question. Since the hypothetical answer is more similar in style to actual documents, it produces better embedding matches. HyDE is useful when queries and documents have different linguistic styles."),
    ("What is self-RAG and how does it differ from standard RAG?",
     "Self-RAG trains the model to decide when to retrieve and to critique its own outputs",
     "Self-RAG (Self-Reflective Retrieval-Augmented Generation) trains language models to generate special reflection tokens that determine when to retrieve, how to use retrieved passages, and whether outputs are relevant and supported. Unlike standard RAG which always retrieves, Self-RAG retrieves adaptively based on the model's assessment of need. The model also critiques its own outputs for groundedness and relevance."),
    ("What is the difference between open-domain and closed-domain QA?",
     "Open-domain QA retrieves from any source; closed-domain QA uses a fixed knowledge base",
     "Open-domain question answering retrieves answers from any large text collection (like Wikipedia or the web) without restricting the domain. Closed-domain QA operates within a specific domain or fixed knowledge base, such as a company's documents or a specific textbook. RAG systems can implement both patterns depending on the scope of the document store."),
    ("What is the significance of the 'lost in the middle' phenomenon for LLMs?",
     "LLMs perform worse at retrieving information from the middle of long contexts",
     "The 'lost in the middle' phenomenon, documented by Liu et al. in 2023, shows that LLMs perform significantly better at utilizing information positioned at the beginning or end of long contexts compared to the middle. This has implications for RAG systems that concatenate many retrieved passages — the most relevant document should ideally be placed first or last. Reranking and careful document ordering can mitigate this issue."),
    ("What is ORPO fine-tuning for LLMs?",
     "Odds Ratio Preference Optimization — a unified SFT and alignment method",
     "ORPO (Odds Ratio Preference Optimization) is a fine-tuning method that combines supervised fine-tuning and preference alignment into a single training objective without a separate reward model. It uses an odds ratio-based penalty to discourage generation of rejected responses while encouraging preferred ones. ORPO was introduced in 2024 as a simpler and more efficient alternative to RLHF and DPO."),
    ("What is Direct Preference Optimization (DPO) for LLM alignment?",
     "A method that directly optimizes the LLM on preference pairs without a reward model",
     "Direct Preference Optimization (DPO) eliminates the need for a separate reward model by directly optimizing the language model on human preference pairs. Given chosen and rejected response pairs, DPO updates the model to increase the probability of chosen responses and decrease rejected ones using a simple binary cross-entropy objective. DPO is simpler than RLHF and achieves comparable or better alignment results."),
    ("What is the Mixtral architecture's key innovation over standard transformers?",
     "Sparse Mixture of Experts with only 2 of 8 experts active per token",
     "Mixtral uses a sparse Mixture of Experts architecture where each transformer layer contains 8 independent expert feed-forward networks, with only 2 experts selected per token via a learned router. This provides the model capacity of 47B parameters while using only 13B active parameters per forward pass, achieving inference speed comparable to a 13B dense model. The sparse activation enables efficient scaling of model capacity."),
    ("What is the purpose of chunking overlap in RAG text preprocessing?",
     "To prevent relevant information at chunk boundaries from being missed",
     "Chunking overlap ensures that text near the boundaries of adjacent chunks appears in both chunks, preventing relevant information from being split and lost. Without overlap, a single sentence or concept straddling a chunk boundary would appear incompletely in both adjacent chunks. Typical overlap of 10-20% of chunk size balances comprehensive coverage with minimizing redundancy."),
    ("What does 'grounding' mean in the context of RAG systems?",
     "Anchoring model outputs to retrieved documents to reduce fabrication",
     "Grounding in RAG systems means anchoring the language model's generated answers to specific retrieved documents, reducing the model's reliance on potentially inaccurate parametric knowledge. A grounded answer can be traced back to supporting evidence in the retrieved context. Grounding is the core mechanism by which RAG reduces hallucinations compared to ungrounded generation."),
    ("What is the difference between extractive and abstractive summarization?",
     "Extractive copies sentences from source; abstractive generates new text",
     "Extractive summarization selects and copies complete sentences or passages directly from the source document to form the summary. Abstractive summarization generates new sentences that may paraphrase, compress, or synthesize information from the source using language models. Modern LLM-based summarization is primarily abstractive, producing more fluent summaries but with higher hallucination risk than extractive methods."),
    ("What is the role of the BERTScore metric in NLP evaluation?",
     "Measuring semantic similarity between generated and reference text using BERT embeddings",
     "BERTScore measures semantic similarity between generated and reference texts by computing cosine similarity between their BERT contextualized embeddings at the token level. Unlike BLEU which uses exact n-gram matching, BERTScore captures semantic equivalence and paraphrases. It computes precision, recall, and F1 scores using greedy token matching between generated and reference token embeddings."),
    ("What is in-context learning in LLMs?",
     "Adapting to new tasks using examples in the prompt without weight updates",
     "In-context learning (ICL) is the ability of LLMs to adapt to new tasks by conditioning on examples provided directly in the input prompt, without any gradient updates to model weights. The model infers the task pattern from the demonstrations and applies it to new inputs. ICL emerges as a capability of large-scale pre-training and enables few-shot task adaptation without fine-tuning."),
    ("What is the difference between fine-tuning and prompt engineering?",
     "Fine-tuning updates model weights; prompt engineering crafts inputs without weight changes",
     "Fine-tuning updates a model's weights by training on task-specific data, permanently modifying the model's behavior. Prompt engineering crafts effective input prompts to elicit desired behavior from a frozen model without changing its weights. Fine-tuning achieves stronger task-specific performance but requires data and compute; prompt engineering is faster and cheaper but limited by the model's capabilities."),
    ("What is model quantization and why is it used?",
     "Reducing model weight precision to decrease memory and increase inference speed",
     "Model quantization reduces the numerical precision of model weights and activations from 32-bit or 16-bit floating point to lower precisions like 8-bit integers or 4-bit formats. This decreases model size, reduces memory bandwidth requirements, and increases inference throughput on hardware with integer compute units. Common quantization methods include post-training quantization (PTQ) and quantization-aware training (QAT)."),
    ("What is the purpose of the attention mask in transformer models?",
     "To prevent attention to padding tokens or future positions",
     "The attention mask in transformer models prevents certain tokens from being attended to during self-attention computation. Padding masks set attention weights to -inf for padding tokens so they don't influence non-padding token representations. Causal masks in decoder-only models prevent tokens from attending to future positions, enforcing the autoregressive property during both training and generation."),
    ("What is knowledge distillation in deep learning?",
     "Training a smaller student model to mimic outputs of a larger teacher model",
     "Knowledge distillation trains a smaller student model to reproduce the soft probability outputs (logits) of a larger, more capable teacher model rather than just the hard training labels. The soft targets from the teacher provide richer supervision signals, helping the student learn the teacher's generalization patterns. Distillation is widely used to compress large LLMs into smaller, faster versions."),
    ("What is the difference between recall and precision in information retrieval?",
     "Recall measures relevant items found; precision measures found items that are relevant",
     "In information retrieval, recall measures the fraction of all relevant documents that were successfully retrieved (retrieved relevant / total relevant), capturing completeness. Precision measures the fraction of retrieved documents that are actually relevant (retrieved relevant / total retrieved), capturing accuracy. There is typically a precision-recall tradeoff: retrieving more documents improves recall but reduces precision."),
    ("What is a hallucination rate in RAG evaluation?",
     "The percentage of generated claims not supported by retrieved documents",
     "Hallucination rate in RAG evaluation measures the proportion of claims or statements in generated answers that cannot be verified or are contradicted by the retrieved context documents. It is computed as the number of unsupported claims divided by the total number of claims, expressed as a percentage. Lower hallucination rates indicate better factual grounding of generated answers to the retrieved evidence."),
    ("What is the difference between parametric and non-parametric knowledge in LLMs?",
     "Parametric knowledge is in model weights; non-parametric is in external storage",
     "Parametric knowledge in LLMs is encoded in the model's billions of weight parameters during pre-training and cannot be updated without retraining. Non-parametric knowledge is stored externally (in document stores, databases, or vector indexes) and retrieved at inference time. RAG systems augment parametric knowledge with non-parametric retrieval, enabling up-to-date information without model retraining."),
    ("What is the 'context window' of a large language model?",
     "The maximum number of tokens a model can process in a single forward pass",
     "The context window of a large language model is the maximum number of tokens it can process simultaneously in a single forward pass, including both input prompt and generated output. Models with larger context windows can process longer documents and maintain longer conversation histories. Context window sizes have grown from 512 tokens in early BERT models to 128K+ tokens in modern models like GPT-4 Turbo and Claude 3."),
]

time_sensitive_entries = []
ts_id_counter = [id_counter[0]]

for i, (question, answer, passage) in enumerate(TIME_SENSITIVE_DATA):
    entry_id = f"ts_{ts_id_counter[0]:05d}"
    ts_id_counter[0] += 1
    time_sensitive_entries.append({
        "id":                entry_id,
        "question":          question,
        "ground_truth":      answer,
        "supporting_passage": passage,
        "passage_id":        entry_id,
        "topic":             "ai_ds_recent",
        "subset":            "time_sensitive"
    })

id_counter[0] = ts_id_counter[0]
print(f"  Time-sensitive: {len(time_sensitive_entries)} entries (hardcoded)")


# ══════════════════════════════════════════════════════════════════
# MERGE AND SAVE
# ══════════════════════════════════════════════════════════════════
new_entries = multihop_entries + adversarial_entries + time_sensitive_entries
dataset.extend(new_entries)

with open(DATASET_PATH, "w", encoding="utf-8") as f:
    json.dump(dataset, f, ensure_ascii=False, indent=2)

print("\n" + "="*60)
print("  FINAL DATASET SUMMARY")
print("="*60)
subsets = {}
for e in dataset:
    s = e.get("subset", "unknown")
    subsets[s] = subsets.get(s, 0) + 1

print(f"  Total entries: {len(dataset)}")
for s, n in sorted(subsets.items()):
    print(f"  {s:<20}: {n}")

print("\nDataset saved. Next: python retrieval/build_index.py")
