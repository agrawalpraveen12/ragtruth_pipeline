import os,sys,json,asyncio,random
sys.path.insert(0,".")
os.makedirs("data/hallurag_eval_v2",exist_ok=True)
from utils.llm_client import ask_async
from tqdm.asyncio import tqdm_asyncio

TOPICS=[
("Machine Learning Algorithms","linear regression coefficients, decision tree Gini impurity, SVM kernel trick, k-means centroids, naive Bayes"),
("Deep Learning Fundamentals","backpropagation, vanishing gradient, activation functions ReLU sigmoid, weight initialization, batch normalization"),
("Convolutional Neural Networks","filters, feature maps, pooling layers, stride, padding, receptive field, depthwise convolution"),
("Recurrent Networks and LSTM","forget gate, cell state, hidden state, vanishing gradient, sequence to sequence, teacher forcing"),
("Transformer Architecture","self-attention, multi-head attention, positional encoding, query key value, encoder decoder, feed forward"),
("Large Language Models","GPT architecture, BERT pretraining, tokenization BPE, context window, temperature, top-p sampling"),
("Generative AI and RAG","retrieval augmented generation, vector embeddings, similarity search, chunking strategies, hallucination"),
("LangChain Framework","chains, agents, memory types, tools, vector stores, document loaders, output parsers, prompt templates"),
("Prompt Engineering","zero-shot, few-shot, chain of thought, system prompt, instruction tuning, RLHF, prompt injection"),
("Fine Tuning and PEFT","LoRA, QLoRA, adapter layers, full fine-tuning, instruction following, catastrophic forgetting"),
("Model Evaluation Metrics","precision recall F1, AUC-ROC, confusion matrix, BLEU score, perplexity, ROUGE, mean average precision"),
("Regularization Techniques","L1 lasso, L2 ridge, dropout rate, early stopping, data augmentation, weight decay"),
("Optimization Algorithms","Adam optimizer, SGD momentum, learning rate schedule, gradient clipping, warmup steps"),
("Feature Engineering","one-hot encoding, label encoding, standardization, normalization, PCA components, feature selection"),
("NLP Fundamentals","TF-IDF formula, word2vec CBOW, GloVe embeddings, named entity recognition, dependency parsing"),
("Computer Vision","object detection YOLO, image segmentation, anchor boxes, IoU, non-max suppression, ResNet skip connections"),
("Reinforcement Learning","Q-learning Bellman equation, policy gradient, reward function, exploration exploitation, PPO algorithm"),
("MLOps and Deployment","model drift, data pipeline, A/B testing, model versioning, containerization, REST API serving"),
("Statistics for DS","p-value interpretation, confidence interval, t-test, chi-square test, Bayes theorem, central limit theorem"),
("Vector Databases","FAISS index, cosine similarity, dot product similarity, approximate nearest neighbor, embedding dimensions"),
]

PROMPT="""You are a senior Data Science and AI professor creating technical exam questions.
Topic: {topic}
Key concepts: {concepts}

Generate 5 challenging technical questions. Each question must:
- Ask about a SPECIFIC fact: formula, value, parameter name, algorithm step
- Have a SHORT precise answer (1-20 words)
- Have a supporting passage (4-6 sentences) that naturally contains the answer

The questions must be HARD enough that an LLM without the passage would likely give WRONG specific details.

Good examples:
Q: "What gate in LSTM controls which information to discard from cell state?"
A: "forget gate"
Q: "What is the formula for calculating attention scores in transformers?"
A: "softmax(QK^T / sqrt(d_k))V"

Output ONLY valid JSON array, no markdown, no explanation:
[{{"question":"...","answer":"...","passage":"..."}}]"""

async def gen(sem,topic,concepts):
    for _ in range(3):
        try:
            r=await ask_async(sem,None,PROMPT.format(topic=topic,concepts=concepts),max_tokens=2000)
            r=r.strip()
            if "```" in r: r=r.split("```")[1].lstrip("json").strip().split("```")[0].strip()
            items=json.loads(r)
            return [(i["question"].strip(),i["answer"].strip(),i["passage"].strip()) for i in items if i.get("question") and i.get("answer") and i.get("passage")]
        except: await asyncio.sleep(2)
    return []

async def main():
    sem=asyncio.Semaphore(8)
    entries=[];eid=0
    for topic,concepts in TOPICS:
        tasks=[gen(sem,topic,concepts) for _ in range(10)]
        results=await tqdm_asyncio.gather(*tasks,desc=f"  {topic[:30]}")
        count=0
        for batch in results:
            for q,a,p in batch:
                if len(q)<15 or len(a)<2 or len(p)<50: continue
                entries.append({
                    "id":f"ds_{eid:05d}",
                    "question":q,
                    "ground_truth":a,
                    "supporting_passage":p,
                    "passage_id":f"ds_{eid:05d}",
                    "topic":topic.lower().replace(" ","_"),
                    "subset":"general_qa",
                    "source":"synthetic_ai_ds",
                    "adversarial_passage":None
                })
                eid+=1;count+=1
        print(f"  {topic}: {count} questions")
    random.shuffle(entries)
    final=entries[:1000]
    json.dump(final,open("data/hallurag_eval_v2/full_dataset.json","w",encoding="utf-8"),ensure_ascii=False,indent=2)
    print(f"\nTotal saved: {len(final)} AI/ML/DL/GenAI questions")
    topics_count={}
    for e in final: topics_count[e["topic"]]=topics_count.get(e["topic"],0)+1
    for t,c in sorted(topics_count.items()): print(f"  {t}: {c}")
    print("\nSample questions:")
    for e in random.sample(final,3):
        print(f"  Topic: {e['topic']}")
        print(f"  Q: {e['question']}")
        print(f"  A: {e['ground_truth']}")
        print(f"  P: {e['supporting_passage'][:120]}...")
        print()

asyncio.run(main())
