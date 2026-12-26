# 1. LLM basics

An LLM predicts the next token from the tokens before it, one token at a time. Every topic in this file (tokenization, attention, sampling, the KV cache, prompting, structured output, training stages) is either a step in that loop or a way to control it.

**[Study guide for this topic](study-guides/01-llm-basics.md)** · [← Back to contents](README.md) · Next: [2. RAG and retrieval metrics →](02-rag-and-retrieval-metrics.md)

## Contents

- [1.1 How one request flows through the model](#11-how-one-request-flows-through-the-model)
- [1.2 Key concepts](#12-key-concepts)
- [1.3 Core formulas](#13-core-formulas)
- [1.4 Read and watch](#14-read-and-watch)
  - [Videos](#videos)
  - [MOOCs (full online courses)](#moocs-full-online-courses)
  - [Courses, repositories and interactive tools](#courses-repositories-and-interactive-tools)
  - [Practice questions online](#practice-questions-online)
- [1.5 Interview Q&A](#15-interview-qa)
  - [Fundamentals](#fundamentals) (Q1–Q7)
  - [Generation and inference](#generation-and-inference) (Q8–Q12)
  - [Prompting and output control](#prompting-and-output-control) (Q13–Q16)
  - [Training, reliability and cost](#training-reliability-and-cost) (Q17–Q21)
  - [Evaluation and scaling](#evaluation-and-scaling) (Q22–Q23)
  - [Structured output and reasoning](#structured-output-and-reasoning) (Q24)
- [1.6 Code](#16-code)
- [1.7 Build project](#17-build-project)
- [Teaching notes](#teaching-notes)

---

## 1.1 How one request flows through the model

1. **Tokenize.** The text becomes a list of token IDs. A BPE tokenizer might split "unbelievable" into `un`, `believ`, `able`.
2. **Embed.** Each ID selects a learned vector of size d_model (4,096 in Llama 3 8B). Position is encoded as well; most current models use RoPE, which rotates the query and key vectors inside each attention layer by an angle that depends on position.
3. **Transformer blocks, repeated N times** (32 in Llama 3 8B). Each block has multi-head self-attention, where tokens exchange information, and a feed-forward network, which processes each token on its own. Residual connections and layer norm wrap both.
4. **Logits.** The final hidden state of the last token is projected onto the vocabulary, giving one score per token (vocabularies range from about 32,000 to more than 250,000 tokens).
5. **Sample.** Temperature, top-k and top-p turn the scores into one chosen token.
6. **Repeat.** The chosen token is appended and the loop returns to step 3 until a stop token or `max_tokens`.
   - **Prefill** processes the whole prompt in parallel. It is compute-bound and sets the time to first token (TTFT).
   - **Decode** produces one token per step. Each step reads every model weight from GPU memory to do a small amount of arithmetic, so its speed is limited by how fast memory can be read (memory-bandwidth-bound), not by arithmetic. It sets tokens per second. The [teaching notes](#the-hardest-idea-explained) work through the numbers.
   - The **KV cache** stores every past token's keys and values so decode steps don't recompute them.

```mermaid
flowchart LR
    A[Prompt text] --> B[Tokenizer] --> C[Embeddings]
    C --> D[N transformer blocks<br/>attention + feed-forward]
    D --> E[Logits over vocabulary] --> F[Sampling<br/>temperature, top-p]
    F --> G[Next token]
    G -->|append, reuse KV cache| D
```

## 1.2 Key concepts

| Concept | What it is | What interviewers check |
| --- | --- | --- |
| Token, BPE | A subword unit. BPE starts from bytes and repeatedly merges the most frequent adjacent pair. English averages about 0.75 words (4 characters) per token, but the ratio depends on the tokenizer. | Cost and context limits are counted in tokens; code and non-English text need more tokens; why models miscount letters in a word |
| Embedding | A learned vector: per token inside the model, or per text from an embedding model used for search | Token embeddings vs sentence embeddings |
| Positional encoding | Gives attention a sense of order: sinusoidal (original paper), learned, RoPE, ALiBi | Attention without positions ignores word order; RoPE scaling extends context length |
| Self-attention | Each token's query is compared with every key; softmax weights then mix the values | The formula, the √d_k scaling, O(n²) cost in sequence length |
| Multi-head, MQA, GQA | h attention heads on d_model/h-sized slices. MQA and GQA let heads share keys and values. | Why several heads; GQA shrinks the KV cache (Llama 3 8B: 32 query heads, 8 KV heads) |
| Causal mask | Token t can attend only to tokens at positions up to t | Decoder-only (GPT) vs encoder (BERT) vs encoder-decoder (T5) |
| Feed-forward, MoE | The per-token MLP holds most parameters. MoE swaps it for many expert MLPs plus a router that picks the top k per token. | Total vs active parameters: Mixtral 8x7B has 47B total, 13B active per token |
| Context window | The maximum number of prompt plus output tokens | Lost in the middle; long context vs RAG; cost grows with length |
| Temperature | Divides the logits before softmax: below 1 sharpens the distribution, above 1 flattens it | Temperature 0 is still not fully deterministic; the Claude API no longer accepts a temperature setting (Q8) |
| Top-k, top-p | Sample from the k most likely tokens, or from the smallest set whose probability adds up to at least p | Top-p adapts to how confident the model is |
| KV cache | Keys and values of past tokens, kept in GPU memory and reused at every decode step | The memory formula; why long contexts limit batch size |
| Prompt (prefix) caching | The KV cache of an identical prompt prefix (system prompt, tool definitions, a long document) is kept and reused by later requests, skipping that part of prefill | Put static content first and the variable part last; prompt caching vs semantic caching (Q21) |
| Prefill vs decode | Parallel processing of the prompt vs generating one token at a time | TTFT vs tokens per second; why output tokens cost more than input tokens |
| System prompt, few-shot, chain-of-thought | Standing instructions; worked examples in the prompt; asking for reasoning before the answer | When examples beat instructions; reasoning models need less explicit chain-of-thought |
| Structured output | Output forced to match a JSON schema, by constrained decoding or by validating and retrying | Grammar-constrained sampling vs prompt-and-retry |
| Function (tool) calling | The model outputs a tool name and arguments; your code runs the tool and returns the result | The model never runs the tool itself |
| Reasoning models | Models trained with reinforcement learning to write a long chain of thought (thinking tokens) before answering | Better on maths, code and planning; slower and dearer |
| Hallucination | Fluent output that the sources or facts don't support | Causes and mitigations |
| Token pricing | Billed per million input and output tokens; output costs about 5 times input (5 to 6 times at Anthropic, OpenAI and Google in Dec 2026); a prompt-cache read costs 0.025 to 0.1 times the input price, depending on the Claude model | Estimating a monthly bill |
| Perplexity | exp of the average negative log-likelihood per token: how many equally likely choices the model is, on average, unsure between | Only comparable between models with the same tokenizer (Q22) |
| Scaling laws | Loss falls predictably as parameters, data and compute grow; Chinchilla gives the compute-optimal split between model size and training tokens | Why current small models are trained far past Chinchilla-optimal (Q23) |
| Pretraining, SFT, RLHF, DPO | Next-token prediction on web-scale text, then instruction tuning, then preference optimization | What each stage changes in the model's behaviour |
| Multimodal input | Images and audio are encoded into tokens the model attends to alongside text | Image tokens count against context and cost |
| Streaming | Tokens are sent to the client as they are generated, usually over server-sent events | Lower perceived latency; parsing partial JSON |
| Prompt vs RAG vs fine-tune | Prompting changes the instructions, RAG supplies knowledge at request time, fine-tuning changes the weights | Try prompting first, RAG for facts that change or need citing, fine-tuning for behaviour, format or a narrow task (topic 9) |
| LoRA, quantization, distillation | Cheaper ways to adapt, shrink or copy a model | Covered in topics 8 and 9 |

## 1.3 Core formulas

Scaled dot-product attention. M is the causal mask: 0 where attention is allowed and minus infinity above the diagonal.

```math
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}} + M\right) V
```

Softmax with temperature T over logits z:

```math
p_i = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}}
```

Pretraining loss: the negative log-likelihood of each token given the tokens before it.

```math
\mathcal{L}(\theta) = -\sum_{t=1}^{n} \log p_\theta(x_t \mid x_{<t})
```

KV cache size. The 2 counts keys and values; L = layers, n_kv = KV heads, d_head = head size, b = bytes per value (2 for fp16).

```math
\text{KV bytes} = 2 \cdot L \cdot n_{kv} \cdot d_{head} \cdot b \cdot \text{tokens} \cdot \text{batch}
```

Worked example, Llama 3 8B in fp16: 2 × 32 × 8 × 128 × 2 = 131,072 bytes (128 KiB) per token, so one 8,192-token sequence holds 1 GiB of KV cache.

## 1.4 Read and watch

| Source | What you get from it |
| --- | --- |
| [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (Vaswani et al., 2017) | The original transformer. Read section 3: attention, multi-head attention and positional encoding. |
| [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) (Jay Alammar) | Step-by-step diagrams of Q, K, V and multi-head attention |
| [3Blue1Brown: Attention in transformers](https://www.3blue1brown.com/lessons/attention) | A visual explanation of what attention computes |
| [Karpathy: Intro to Large Language Models](https://www.youtube.com/watch?v=zjkBMFhNj_g) | One-hour overview: pretraining, fine-tuning, tools, security |
| [Karpathy: Let's build the GPT Tokenizer](https://www.youtube.com/watch?v=zduSFxRajkE) | BPE from scratch and the problems tokenization causes |
| [Hugging Face: Byte-Pair Encoding tokenization](https://huggingface.co/learn/llm-course/chapter6/5) | A short written walk-through of BPE training |
| [Karpathy: Let's build GPT from scratch](https://www.youtube.com/watch?v=kCc8FmEb1nY) | Code a small GPT, including attention and the causal mask |
| [RoFormer (RoPE)](https://arxiv.org/abs/2104.09864) | Rotary position embeddings, used by Llama, Qwen and Mistral |
| [GQA](https://arxiv.org/abs/2305.13245) | Grouped-query attention and why it shrinks the KV cache |
| [FlashAttention](https://arxiv.org/abs/2205.14135) | Exact attention computed in tiles, with memory linear in sequence length |
| [Lost in the Middle](https://arxiv.org/abs/2307.03172) (Liu et al., 2023) | Models use information at the start and end of a long context better than in the middle |
| [Chain-of-Thought Prompting](https://arxiv.org/abs/2201.11903) (Wei et al., 2022) | The paper that showed step-by-step reasoning improves multi-step tasks |
| [InstructGPT](https://arxiv.org/abs/2203.02155) (Ouyang et al., 2022) | The SFT, reward model and PPO pipeline behind RLHF |
| [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) (Thinking Machines, 2025) | Why temperature 0 still gives different outputs (batch size changes the order of floating-point additions) and how batch-invariant kernels fix it (Q8) |
| [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361) (Kaplan et al., 2020) and [Chinchilla](https://arxiv.org/abs/2203.15556) (Hoffmann et al., 2022) | Loss as a power law in parameters, data and compute; the compute-optimal balance of model size and training tokens (Q23) |
| [Mixtral of Experts](https://arxiv.org/abs/2401.04088) (2024) | A sparse MoE model: 8 experts, 2 active per token |
| [Anthropic: Prompt engineering overview](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/overview) | Practical prompting techniques from a model provider |
| [Let Me Speak Freely?](https://arxiv.org/abs/2408.02442) (2024), [.txt's reply](https://blog.dottxt.ai/say-what-you-mean.html) and [CRANE](https://arxiv.org/abs/2502.09061) (2025) | Whether forcing a format lowers reasoning accuracy, the argument against, and reasoning before constraining (Q24) |
| [Claude docs: Structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs) | Constrained decoding with JSON schemas, used in [1.6.5](#165-count-tokens-and-get-structured-output-with-the-anthropic-sdk) |
| [Claude docs: Token counting](https://platform.claude.com/docs/en/build-with-claude/token-counting) | Counting tokens before sending a request |
| [Claude docs: Prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching) and [Pricing](https://platform.claude.com/docs/en/about-claude/pricing) | How prefix caching works and what cache reads and writes cost |

Everything below is free to use. Lengths and upload dates come from YouTube; repositories were checked on GitHub (stars, last update, not archived) on 20 Dec 2026.

### Videos

| Video | Length | What it covers |
| --- | --- | --- |
| [3Blue1Brown: Large Language Models explained briefly](https://www.youtube.com/watch?v=LPZh9BOjkQs) (2024) | 8 min | The whole pipeline in one picture. Watch this first. |
| [3Blue1Brown: Transformers, the tech behind LLMs](https://www.youtube.com/watch?v=wjZofJX0v4M) (2024) | 27 min | Tokens, embeddings, the unembedding matrix, softmax and temperature ([1.1](#11-how-one-request-flows-through-the-model)) |
| [3Blue1Brown: Attention in transformers, step-by-step](https://www.youtube.com/watch?v=eMlx5fFNoYc) (2024) | 26 min | Queries, keys and values, the causal mask, multi-head attention ([1.6.2](#162-scaled-dot-product-and-multi-head-attention-in-numpy)) |
| [3Blue1Brown: How might LLMs store facts](https://www.youtube.com/watch?v=9-Jl0dxWQs8) (2024) | 23 min | What the MLP blocks do between attention layers |
| [StatQuest: Transformer Neural Networks, Clearly Explained](https://www.youtube.com/watch?v=zxQyTK8quyY) (2023) | 36 min | How a transformer works, one step at a time, on a short translation example |
| [Umar Jamil: LLaMA explained: KV cache, RoPE, RMSNorm, GQA, SwiGLU](https://www.youtube.com/watch?v=Mn_9W1nCFLo) (2023) | 1 h 11 min | The parts of a modern decoder that [1.2](#12-key-concepts) and [1.3](#13-core-formulas) list, with the maths |
| [Umar Jamil: Attention is all you need, model explanation with maths](https://www.youtube.com/watch?v=bCz4OMemCcA) (2023) | 58 min | The original transformer, training and inference |
| [Stanford CS229: Building Large Language Models](https://www.youtube.com/watch?v=9vM4p9NN0Ts) (2024) | 1 h 45 min | A guest lecture by Yann Dubois on building a ChatGPT-like model: pretraining and post-training (SFT, RLHF), with the data, algorithms and evaluation for each |
| [Karpathy: Deep Dive into LLMs like ChatGPT](https://www.youtube.com/watch?v=7xTGNNLPyMI) (2025) | 3 h 31 min | Data, tokenization, training, SFT, RLHF, hallucinations, tool use, reasoning models; covers most of this topic |
| [Karpathy: How I use LLMs](https://www.youtube.com/watch?v=EWvNQjAaOHw) (2025) | 2 h 11 min | Context windows, tools, reasoning models and file inputs from the user's side |
| [Karpathy: Let's reproduce GPT-2 (124M)](https://www.youtube.com/watch?v=l8pRSuU81PU) (2024) | 4 h 1 min | Train a GPT-2 end to end; watch after "Let's build GPT" in the table above |
| [Grant Sanderson: Visualizing transformers and attention](https://www.youtube.com/watch?v=KJtZARuO3JY) (2024) | 58 min | A talk that summarises chapters 5–7 of the 3Blue1Brown series |

Playlists: [3Blue1Brown: Neural networks](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi) (chapters 1–7, from neurons to transformers), [Karpathy: Neural Networks: Zero to Hero](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ) (backpropagation to GPT, in code), [Stanford CS336: Language Modeling from Scratch, Spring 2026](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV) ([Spring 2025](https://www.youtube.com/playlist?list=PLoROMvodv4rOY23Y0BoGoBGgQ1zmU_MT_)) (a full graduate course: tokenization, architectures, GPUs, scaling, data, alignment).

### MOOCs (full online courses)

Full courses with a syllabus and a sequence of lectures, from universities and course platforms. The lectures and materials are free unless the row says otherwise. Checked on 20 Dec 2026.

| Course | Format and cost | What it covers |
| --- | --- | --- |
| [Stanford CS224N: Natural Language Processing with Deep Learning](https://web.stanford.edu/class/cs224n/) ([Spring 2024 lectures](https://www.youtube.com/playlist?list=PLoROMvodv4rOaMFbaqxPDoLWjDaRAdP9D)) | Free lecture videos (Christopher Manning), slides and assignments. The course runs every Winter; Spring 2024 is the latest public recording | Word vectors, neural networks, attention and transformers, pretraining and post-training. The university course behind most of [1.1](#11-how-one-request-flows-through-the-model) and [1.2](#12-key-concepts) |
| [MIT 6.S191: Introduction to Deep Learning](https://introtodeeplearning.com/) ([YouTube playlist](https://www.youtube.com/playlist?list=PLtBw6njQRU-rwp5__7C0oIVt26ZgjG9NI)) | Free lectures and software labs, updated every year | Neural network basics, sequence models, attention and generative models. Take this first if backpropagation and attention are new to you |
| [Stanford CS25: Transformers United](https://web.stanford.edu/class/cs25/) ([YouTube playlist](https://www.youtube.com/playlist?list=PLoROMvodv4rNiJRchCzutFw5ItR_Z27CM)) | Free; a seminar of guest talks, one season a year (V6 is the current one) | Talks by researchers from the major labs on transformer architectures, scaling, reasoning and current research. Pick talks by title; there is no fixed order |
| [Kaggle and Google: 5-Day Gen AI Intensive](https://www.kaggle.com/learn-guide/5-day-genai) | Free and self-paced; needs a Kaggle account. Whitepapers, codelabs and livestream recordings | One day each on foundational models and prompt engineering, embeddings and vector stores, agents, domain-specific LLMs, and MLOps for generative AI |
| [DeepLearning.AI and AWS: Generative AI with Large Language Models](https://www.coursera.org/learn/generative-ai-with-llms) | Coursera. Not free by default: enrolling starts a free trial or needs Coursera Plus. Some courses also offer "Full Course, No Certificate" on the enrol page, so check there first. 3 modules | The LLM project lifecycle, the transformer, scaling laws, fine-tuning and deployment, at an introductory level. Overlaps with topics 8 and 9 |
| [fast.ai: Practical Deep Learning for Coders](https://course.fast.ai/) | Free videos, book and notebooks | Training models from the first lesson and learning the theory afterwards: neural net foundations, NLP, a model from scratch and random forests. Take it in place of MIT 6.S191 if you prefer to start from code |

### Courses, repositories and interactive tools

| Resource | What you get from it |
| --- | --- |
| [Hugging Face LLM Course](https://huggingface.co/learn/llm-course) | Transformers, tokenizers and fine-tuning with the Hugging Face libraries, chapter by chapter |
| [Stanford CS336 course site](https://cs336.stanford.edu/) (Spring 2026) and [assignment 1](https://github.com/stanford-cs336/assignment1-basics) | Lectures plus an assignment that has you implement a BPE tokenizer, a transformer language model and AdamW yourself, with tests |
| [karpathy/nn-zero-to-hero](https://github.com/karpathy/nn-zero-to-hero), [karpathy/minbpe](https://github.com/karpathy/minbpe), [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT) | The notebooks for the Zero to Hero videos, a minimal BPE tokenizer with exercises, and a small GPT training codebase |
| [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) | Notebooks that build a GPT in PyTorch step by step: tokenization, attention, pretraining, fine-tuning (the code for Sebastian Raschka's book) |
| [mlabonne/llm-course](https://github.com/mlabonne/llm-course) | A roadmap of LLM fundamentals, the LLM scientist and the LLM engineer tracks, with Colab notebooks |
| [Anthropic: Interactive prompt engineering tutorial](https://github.com/anthropics/prompt-eng-interactive-tutorial) | Prompting lessons as notebooks with exercises and answer keys |
| [Prompt Engineering Guide](https://www.promptingguide.ai/) ([GitHub](https://github.com/dair-ai/Prompt-Engineering-Guide)) | Prompting techniques (few-shot, chain-of-thought, ReAct and others) with papers and examples |
| [Transformer Explainer](https://poloclub.github.io/transformer-explainer/) | Runs GPT-2 in the browser; type a prompt and inspect embeddings, attention and the next-token probabilities, and change the temperature |
| [LLM Visualization](https://bbycroft.net/llm) | A 3D walk-through of every matrix multiplication in a small GPT |
| [Tiktokenizer](https://tiktokenizer.vercel.app/) and [openai/tiktoken](https://github.com/openai/tiktoken) | See how different tokenizers split the same text; count tokens in code |
| [Jay Alammar: The Illustrated GPT-2](https://jalammar.github.io/illustrated-gpt2/) | Diagrams of a decoder-only model, masked self-attention and sampling |
| [Lilian Weng: The Transformer Family Version 2.0](https://lilianweng.github.io/posts/2023-01-27-the-transformer-family-v2/) | A survey of transformer variants: attention patterns, positional encodings, long context, efficiency |
| [Steve Brunton on YouTube](https://www.youtube.com/@Eigensteve) | Lecture series on the maths under ML: linear algebra and the SVD, optimization, data-driven science. Useful if the linear algebra in [1.3](#13-core-formulas) is rusty |
| [Seeing Theory](https://seeing-theory.brown.edu/) and [Explained Visually](https://setosa.io/ev/) | Interactive visuals: probability and statistics (Brown University), and PCA, eigenvectors, Markov chains and least squares |
| [MLU-Explain](https://mlu-explain.github.io/) and [TensorFlow Playground](https://playground.tensorflow.org/) | Visual essays on core ML concepts from Amazon's Machine Learning University, and a small neural network you train in the browser while changing layers, activations and regularization |

### Practice questions online

Answer each question out loud before reading the answer, then compare it with [1.5](#15-interview-qa).

| Source | Questions for this topic | Answers |
| --- | --- | --- |
| [KalyanKS-NLP: LLM Interview Questions and Answers Hub](https://github.com/KalyanKS-NLP/LLM-Interview-Questions-and-Answers-Hub) | 100+ questions; Q1–Q25 cover tokenization, embeddings, self-attention, masking and the KV cache | In the repository (the author also sells a book; it isn't needed) |
| [AI Engineer Interview Questions: LLM fundamentals](https://github.com/ombharatiya/AI-Engineer-Interview-Questions/tree/main/02-llm-fundamentals) and [prompt engineering and context](https://github.com/ombharatiya/AI-Engineer-Interview-Questions/tree/main/03-prompt-engineering-and-context) | A crash course followed by 69 and 54 questions | In the repository |
| [AI Engineer Interview Questions: coding challenges](https://github.com/ombharatiya/AI-Engineer-Interview-Questions/tree/main/12-coding-challenges) | Implement it yourself in NumPy, then run the tests: attention, BPE tokenizer, sampling, positional encodings, layer norm and softmax, KV cache, a mini GPT forward pass, constrained JSON decoding | A reference solution and tests in each file |
| [Awesome Generative AI Guide: 62 common GenAI questions](https://github.com/aishwaryanr/awesome-generative-ai-guide/blob/main/interview_prep/60_gen_ai_questions.md) | The "Large Language Models" (17) and "Embeddings" (14) sections | In the file |
| [AI Engineering Interview Questions (Amit Shekhar): LLM fundamentals](https://github.com/amitshekhariitbhu/ai-engineering-interview-questions#llm-fundamentals) and [prompt engineering](https://github.com/amitshekhariitbhu/ai-engineering-interview-questions#prompt-engineering) | 89 and 32 questions (counted 20 Dec 2026; the repository is updated often) | 75 of 89 and 14 of 32 link to an answer on the author's blog or YouTube channel; the rest have no answer |
| [LLMInterviewQuestions: prompt engineering and basics](https://github.com/llmgenai/LLMInterviewQuestions#prompt-engineering--basics-of-llm) and [language models internal working](https://github.com/llmgenai/LLMInterviewQuestions#language-models-internal-working) | Question lists collected from interviews at large companies | Questions only; the answers are in a paid course |
| [TensorTonic](https://www.tensortonic.com/) | ML coding problems solved in the browser, from basic functions to transformer parts | The free plan has 700+ problems with an official solution each. The full set needs a paid plan (checked 26 Dec 2026) |

## 1.5 Interview Q&A

Answer each question out loud before opening it. A strong answer gives the mechanism, then a number or a production consequence.

### Fundamentals

<details>
<summary><b>Q1. What is a token, and why do LLM APIs bill per token instead of per word?</b></summary>

A token is a subword unit produced by the tokenizer. BPE tokenizers start from bytes and merge the most frequent adjacent pairs into new tokens, so common words become one token while rare words, numbers and code split into several. English averages about 0.75 words (4 characters) per token with OpenAI's tokenizers; other tokenizers differ, and Claude 4.7 and later models produce about 30% more tokens for the same text than earlier Claude models ([pricing page](https://platform.claude.com/docs/en/about-claude/pricing)), so count tokens with the tokenizer of the model you will use. The model's compute and memory grow with the number of tokens, and context limits are counted in tokens, so billing follows tokens. Two consequences: languages other than English often need several times more tokens for the same content, and models are poor at character-level tasks ("how many r's in strawberry") because they see tokens, not letters.

</details>

<details>
<summary><b>Q2. Walk me through what happens inside a decoder-only transformer when it generates one token.</b></summary>

Tokenize the prompt, look up an embedding for each token, and encode position (RoPE rotates Q and K inside each attention layer). Pass the sequence through N blocks; each block runs masked multi-head self-attention, then a feed-forward network, each wrapped in a residual connection and layer norm. Project the last position's hidden state onto the vocabulary to get logits, apply temperature and top-p, and sample a token. Append it and repeat. The first pass over the prompt is prefill; every later pass is a decode step that uses the KV cache. Section [1.1](#11-how-one-request-flows-through-the-model) lists the steps.

</details>

<details>
<summary><b>Q3. Explain self-attention. Why divide by √d_k?</b></summary>

Each token is projected into a query, a key and a value. The token's query is dotted with every key to score how relevant each other token is; softmax turns the scores into weights that sum to 1; the output is the weighted sum of the values. This lets any token take information from any earlier token, regardless of distance. The scaling: if the components of q and k have variance 1, their dot product has variance d_k. Large scores push softmax towards a one-hot output where gradients are close to zero. Dividing by √d_k brings the variance back to about 1.

</details>

<details>
<summary><b>Q4. Why use several attention heads? What are MQA and GQA?</b></summary>

Each head attends in its own d_model/h-sized subspace, so different heads can track different relations (syntax, coreference, nearby position) for the same total compute as one large head. In multi-query attention (MQA) all query heads share one key/value head; in grouped-query attention (GQA) groups of query heads share one. Llama 3 8B has 32 query heads and 8 KV heads, so its KV cache is 4 times smaller than with full multi-head attention. That allows larger batches and faster decoding at a small cost in quality.

</details>

<details>
<summary><b>Q5. How does attention cost grow with sequence length, and how do long-context models handle it?</b></summary>

Compute grows as O(n² · d), and a naive implementation also stores the n × n score matrix. FlashAttention computes exact attention in tiles held in fast on-chip memory and never stores the full matrix, so memory becomes linear in n and it runs several times faster. Other approaches: sliding-window attention (each token sees only the last w tokens), sparse attention, and RoPE scaling methods such as position interpolation and YaRN that extend a model beyond its trained length. The KV cache still grows linearly with n, so long contexts stay memory-bound.

</details>

<details>
<summary><b>Q6. Why do transformers need positional encodings? How does RoPE work?</b></summary>

Attention is permutation-equivariant: shuffle the input tokens and the outputs shuffle the same way, so without position information "dog bites man" and "man bites dog" look alike. RoPE splits the query and key vectors into pairs of dimensions and rotates each pair by an angle proportional to the token's position, with a different frequency per pair. The dot product of a rotated query at position m and a rotated key at position n then depends only on m − n, so the model sees relative distance. RoPE adds no parameters, works with the KV cache, and can be stretched to longer contexts by scaling the angles.

</details>

<details>
<summary><b>Q7. Compare encoder-only, decoder-only and encoder-decoder models.</b></summary>

Encoder-only (BERT) attends in both directions and is trained to fill in masked tokens; it suits classification, named-entity recognition and embeddings. Decoder-only (GPT, Llama, Claude) uses a causal mask and is trained on next-token prediction; it suits generation, and since any task can be written as text generation, one objective scales to everything. That is why LLMs are decoder-only. Encoder-decoder (T5, BART) reads the input in both directions and generates with a decoder that attends to it; it was the standard for translation and summarization.

</details>

### Generation and inference

<details>
<summary><b>Q8. With temperature 0, do you get the same answer every time?</b></summary>

Not guaranteed. Temperature 0 means greedy decoding (always take the highest-scoring token), which is deterministic in theory. In practice the main cause of variation is that the provider batches your request with other users' requests, and the batch size depends on server load. GPU kernels choose a different order of floating-point additions for different batch sizes, floating-point addition is not associative, so the logits change slightly, and when two tokens are close the chosen token flips; every later token then differs. Thinking Machines ([Horace He, Sep 2025](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)) sampled 1,000 completions at temperature 0 from Qwen3-235B and got 80 different outputs; with batch-invariant kernels all 1,000 were identical, at a cost in speed (26 s vs 42 s on their benchmark). MoE routing and model updates add more variation. For reproducibility, pin the model version, log the full prompt and parameters, and test with eval sets and scores rather than exact string matches. On the Claude API the question has changed: Claude 4.7 and later models accept only the default sampling values, and API version `2026-10-21` (Python SDK 2.0 and later) returns a 400 error for `temperature`, `top_p` or `top_k` on every model, even at the default value ([migration guide](https://platform.claude.com/docs/en/api/migration-2026-10-21)). So run each eval case several times and measure the variation instead.

</details>

<details>
<summary><b>Q9. Top-k vs top-p: how do they differ, and which would you use?</b></summary>

Top-k always keeps k tokens. When the model is confident, k = 50 still lets unlikely tokens in; when it is unsure, 50 may be too few. Top-p (nucleus sampling) keeps the smallest set of tokens whose probabilities add up to p, so the set shrinks when the model is confident and grows when it is not. Common settings: temperature 0 for extraction and classification; temperature around 0.7 with top-p 0.9 to 0.95 for open-ended writing. Tune temperature or top-p, usually not both, and check with evals. These settings apply to self-hosted models and to providers that still accept them; the Claude API no longer does (Q8). Code: [1.6.3](#163-temperature-top-k-and-top-p-sampling).

</details>

<details>
<summary><b>Q10. What is the KV cache, and why does it matter in production?</b></summary>

At each decode step the new token's query must attend to the keys and values of every earlier token. The KV cache stores those keys and values for every layer, so each step computes projections only for the new token instead of reprocessing the whole prefix. The cost is memory: using the formula in [1.3](#13-core-formulas), Llama 3 8B needs 128 KiB per token in fp16, so one 8,192-token sequence takes 1 GiB. KV memory, not compute, usually caps how many requests a GPU can serve at once. That is why GQA, PagedAttention in vLLM, KV-cache quantization and prefix caching exist (topic 8). Code: [1.6.4](#164-the-kv-cache-gives-the-same-output-with-less-work).

</details>

<details>
<summary><b>Q11. Why is prefill fast and decode slow? Why do output tokens cost more than input tokens?</b></summary>

Prefill processes all prompt tokens at once as large matrix multiplications, so the GPU's compute units stay busy (compute-bound). Decode generates one token per step, and every step must read all model weights and the KV cache from GPU memory to do a small amount of arithmetic (memory-bandwidth-bound). An output token therefore uses much more GPU time than an input token, and providers price output tokens about 5 times higher (5 to 6 times at Anthropic, OpenAI and Google in Dec 2026). The matching metrics: time to first token (queueing plus prefill) and time per output token.

</details>

<details>
<summary><b>Q12. The context window is full. What do you do? Is a longer context always better?</b></summary>

Options: summarize or drop old turns (compaction), retrieve only the relevant chunks instead of whole documents, keep state in external memory and fetch it on demand, or move to a longer-context model. Never let the system prompt be the part that gets cut. Longer is not always better: models use information at the start and end of the context more reliably than in the middle ("Lost in the Middle", 2023), and cost and latency grow with every token. A large or frequently changing corpus still needs retrieval. To measure the effect in your own system, see [topic 3 Q38](03-ai-agents-memory-and-mcp.md#context-memory-and-completion).

</details>

### Prompting and output control

<details>
<summary><b>Q13. What goes in the system prompt? When do few-shot examples and chain-of-thought help?</b></summary>

The system prompt holds the role, rules, output format and context that apply to every turn; the model gives it priority over user turns. Few-shot examples help when the format or judgement is easier to show than to describe (labelling edge cases, a house style); use 3 to 5 varied examples, because the model copies their patterns, including mistakes. Chain-of-thought (reasoning before answering) helps multi-step maths, logic and planning, and adds little for lookups or simple classification. Reasoning models do this internally, so prompts for them should state the goal and constraints instead of prescribing the steps.

</details>

<details>
<summary><b>Q14. How do you get reliable JSON from an LLM?</b></summary>

Three levels. (1) Describe the schema in the prompt with an example: usually works, sometimes breaks. (2) Function calling with a JSON schema for the arguments. (3) Constrained decoding: the API compiles the schema into a grammar and masks every token that would break it, so the output always parses (Claude's `output_config.format` and strict tool use, OpenAI's `json_schema` mode, or Outlines and XGrammar for self-hosted models). Then still validate the values with Pydantic (ranges, business rules), and handle the cases where the schema can break: a response cut off at `max_tokens` and a refusal. Keep schemas flat with few optional fields, and put any reasoning field before the answer field (Q24). Code: [1.6.5](#165-count-tokens-and-get-structured-output-with-the-anthropic-sdk).

</details>

<details>
<summary><b>Q15. How does function calling work? Does the model execute the tool?</b></summary>

You send tool definitions (name, description, JSON schema for the inputs) with the request. The model replies with a tool-use block containing the tool name and arguments and stops. Your code validates the arguments, runs the tool, and sends the result back as a tool-result message; the model then continues, possibly calling more tools. The model never executes anything itself. Your code is where authorization, input validation and human approval belong. Topic 3 builds a full agent loop.

</details>

<details>
<summary><b>Q16. What is a reasoning model, and when would you not use one?</b></summary>

A reasoning model is trained with reinforcement learning on tasks whose answers can be checked (maths, code) to write a long chain of thought in thinking tokens before giving the answer. It does better on multi-step problems, planning and hard coding tasks. Avoid it when latency or cost matter more and the task is simple: classification, extraction, routing, short chat replies. Thinking tokens are billed as output tokens, and most APIs let you set a thinking budget or effort level.

</details>

### Training, reliability and cost

<details>
<summary><b>Q17. What do pretraining, SFT, RLHF and DPO each do?</b></summary>

Pretraining: next-token prediction on trillions of tokens. The model learns language and facts but does not reliably follow instructions. Supervised fine-tuning (SFT): training on (prompt, ideal response) pairs teaches instruction following and format. RLHF: people rank pairs of responses, a reward model is trained on the rankings, and the policy is optimized against that reward with PPO, with a KL penalty that keeps it close to the SFT model. DPO skips the reward model and the RL loop: it trains directly on preference pairs with a classification-style loss, which is simpler and more stable. Topic 9 goes further.

</details>

<details>
<summary><b>Q18. Why do LLMs hallucinate, and how do you reduce it?</b></summary>

Causes: the model is trained to produce plausible continuations, not checked facts; its knowledge is compressed and lossy; training rewards answering over saying "I don't know"; it has a knowledge cutoff; and prompts can be ambiguous. Reductions: ground answers in retrieved documents and require citations; allow and instruct "I don't know"; use a low temperature for factual tasks where the API allows it; ask the model to quote the source before answering; add a verification step (an LLM judge scoring faithfulness against the sources); and measure the hallucination rate with evals (topic 4).

</details>

<details>
<summary><b>Q19. What is a mixture-of-experts model? Explain total vs active parameters.</b></summary>

In an MoE layer the feed-forward network is replaced by several expert networks and a router that sends each token to the top k experts. Mixtral 8x7B has 8 experts per layer with 2 active per token: 47B parameters in total, 13B used per token. You get roughly the compute cost of a 13B model with the capacity of a much larger one. The costs: every expert must sit in GPU memory, training needs a load-balancing loss so tokens don't all go to a few experts, and serving needs expert parallelism across GPUs.

</details>

<details>
<summary><b>Q20. How would you estimate the monthly cost of an LLM feature?</b></summary>

Cost per day = requests × (input tokens × input price + output tokens × output price) / 1,000,000. Example with illustrative prices of $3 input and $15 output per million tokens: 50,000 requests a day with 2,000 input and 300 output tokens each gives 100M input tokens ($300) and 15M output tokens ($225), so $525 a day or about $15,750 a month. Ways to cut it: prompt caching for the repeated system prompt (Q21), routing easy requests to a smaller model, trimming retrieved context, capping output length, and batch APIs for offline jobs (often 50% cheaper).

</details>

<details>
<summary><b>Q21. What is prompt caching, and how does it differ from semantic caching?</b></summary>

Prompt caching (also called prefix caching) keeps the KV cache computed for a prompt prefix, such as the system prompt, tool definitions or a long document, so a later request that starts with the identical prefix skips that part of prefill. It cuts time to first token and cost: on Claude, writing to the 5-minute cache costs 1.25 times the base input price and a cache read costs 0.025 to 0.1 times, depending on the model (0.05 on Claude Sonnet 5.5 and Opus 5.5), so the 5-minute cache pays off after one read and the 1-hour cache (2 times to write) after two ([pricing](https://platform.claude.com/docs/en/about-claude/pricing), [prompt caching docs](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)). It needs an exact prefix match, so put static content first and the user's question last.

Semantic caching is an application-level cache: embed the incoming question, find a stored question whose cosine similarity is above a threshold, and return its stored answer without calling the model. It saves the whole call but can return a wrong answer for questions that look alike and mean different things ("cancel my order" vs "cancel my subscription"), so the threshold needs tuning and evals. Topic 6 builds one.

</details>

### Evaluation and scaling

<details>
<summary><b>Q22. What is perplexity, and when is it the wrong metric?</b></summary>

Perplexity is the exponential of the average negative log-likelihood per token on held-out text: exp(𝓛 / n), where 𝓛 is the pretraining loss from [1.3](#13-core-formulas) summed over n tokens. It is the cross-entropy (log loss) you know from classification, applied to every next-token prediction and then exponentiated. If the model gives the correct next token a probability of 0.25 on average (geometric mean), perplexity is 4: the model is as unsure as if it were choosing among 4 equally likely tokens. Lower is better. It is the right metric for comparing checkpoints of one model, or models with the same tokenizer, on the same text. It is the wrong metric in three cases. Across tokenizers: a tokenizer with longer tokens has fewer, harder predictions, so the numbers aren't comparable; use bits per byte instead. For assistants: instruction tuning and RLHF often raise perplexity on web text while making the model far more useful. For product quality: it says nothing about whether an answer is correct, grounded or safe, which needs task evals (topic 4).

</details>

<details>
<summary><b>Q23. What do scaling laws say, and why are small models now trained on far more data than Chinchilla recommends?</b></summary>

Kaplan et al. (2020) found that pretraining loss falls as a power law in parameters, training tokens and compute, so the loss of a large run can be predicted from small runs. Chinchilla (Hoffmann et al., 2022) asked how to split a fixed compute budget between model size and data, and found the two should grow together: "for every doubling of model size the number of training tokens should also be doubled". Their fitted models work out to about 20 training tokens per parameter. Chinchilla itself, 70B parameters trained on 1.4T tokens, used the same compute as Gopher (280B parameters, 300B tokens) and outperformed it. Current small models go far past that ratio: Llama 3 8B was pretrained on over 15T tokens, about 1,900 tokens per parameter. The reason is that Chinchilla minimizes training compute only. A model is trained once but served millions of times, and serving cost depends on model size, so a smaller model trained for longer costs more to train and less in total. Interview follow-up: scaling laws predict loss, not specific abilities, and the available supply of high-quality text is now a constraint.

</details>

### Structured output and reasoning

<details>
<summary><b>Q24. Does forcing JSON output make a model worse?</b></summary>

It can on tasks that need reasoning, mostly when the format leaves no room to reason before the answer. A model writes fields in order, so a field can only use what was written before it. If `answer` comes before `reasoning`, the reasoning only explains an answer already given.

The evidence is mixed, so give both sides:

- **It hurts:** [Let Me Speak Freely?](https://arxiv.org/abs/2408.02442) (Tam et al., 2024) found lower accuracy on reasoning tasks under format restrictions, and more loss with stricter formats. On classification tasks, JSON mode was competitive and sometimes better. In one of its reasoning tasks, every GPT-3.5 Turbo answer in JSON mode put the answer key before the reason key.
- **It doesn't have to:** [.txt re-ran one of the tasks](https://blog.dottxt.ai/say-what-you-mean.html) with Llama 3 8B, matched prompts and a reasoning field first. Structured JSON scored 0.77, unstructured JSON 0.73. The company builds structured-output tools, so it has an interest in this result.
- **A way to get both:** [CRANE](https://arxiv.org/abs/2502.09061) (ICML 2025) lets the model reason freely and constrains only the final answer. It gained up to 10 points over constrained and unconstrained baselines on symbolic reasoning tasks.

What I would do: put the reasoning field first and make it required, or use a model that thinks before it writes the output. If accuracy still drops, answer in free text and convert to JSON with a second, cheaper call. Then compare the versions on my own eval set. For simple extraction I'd use the schema directly.

A detail for Claude: JSON outputs keep required properties in the order of your schema, but optional ones can appear in any position, and strict tool inputs can come in any order ([schema rules](https://platform.claude.com/docs/en/build-with-claude/structured-outputs/schema-rules), checked 26 Dec 2026). So use JSON outputs when the order matters. Code: [1.6.6](#166-check-that-a-schema-asks-for-reasoning-first).

</details>

## 1.6 Code

All scripts are in [`code/01_llm_basics/`](code/01_llm_basics/). Samples 1.6.1 to 1.6.4 need only NumPy and were run on 12 Dec 2026; the printed output is shown under each. Sample 1.6.5 needs `pip install anthropic pydantic` and an `ANTHROPIC_API_KEY`; its syntax was checked but it was not run. Sample 1.6.6 needs only the standard library and was run on 26 Dec 2026.

### 1.6.1 Train a BPE tokenizer from scratch

Interviewers ask this to see whether you understand where tokens come from. File: [`bpe.py`](code/01_llm_basics/bpe.py)

```python
from collections import Counter

def train_bpe(text: str, num_merges: int):
    """Learn BPE merges over UTF-8 bytes, the way GPT-style tokenizers do."""
    ids = list(text.encode("utf-8"))          # start from 256 byte tokens
    merges = {}                               # (a, b) -> new token id
    for new_id in range(256, 256 + num_merges):
        pairs = Counter(zip(ids, ids[1:]))
        if not pairs:
            break
        best = max(pairs, key=pairs.get)      # most frequent adjacent pair
        merges[best] = new_id
        out, i = [], 0
        while i < len(ids):                   # replace every occurrence
            if i < len(ids) - 1 and (ids[i], ids[i + 1]) == best:
                out.append(new_id); i += 2
            else:
                out.append(ids[i]); i += 1
        ids = out
    return merges, ids

text = "low lower lowest newer newest " * 20
merges, ids = train_bpe(text, num_merges=10)
print(f"bytes: {len(text.encode())}, tokens after 10 merges: {len(ids)}")
print("first merges:", list(merges.items())[:3])
```

```text
bytes: 600, tokens after 10 merges: 161
first merges: [((119, 101), 256), ((108, 111), 257), ((32, 257), 258)]
```

The first merge joins bytes 119 and 101 ("w" + "e"), the most frequent pair; 10 merges compress 600 bytes into 161 tokens.

### 1.6.2 Scaled dot-product and multi-head attention in NumPy

A common live-coding question. File: [`attention.py`](code/01_llm_basics/attention.py)

```python
import numpy as np

def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)   # subtract the max for numerical stability
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)

def attention(Q, K, V, causal=True):
    """Q, K, V: (seq, d_k). Returns (seq, d_k) and the attention weights."""
    d_k = Q.shape[-1]
    scores = Q @ K.T / np.sqrt(d_k)            # (seq, seq): each query against each key
    if causal:                                 # token t may only look at tokens <= t
        mask = np.triu(np.ones_like(scores, dtype=bool), k=1)
        scores = np.where(mask, -np.inf, scores)
    weights = softmax(scores)                  # each row sums to 1
    return weights @ V, weights

def multi_head_attention(X, Wq, Wk, Wv, Wo, n_heads):
    """X: (seq, d_model). W*: (d_model, d_model)."""
    seq, d_model = X.shape
    d_head = d_model // n_heads
    Q, K, V = X @ Wq, X @ Wk, X @ Wv
    heads = []
    for h in range(n_heads):                   # each head attends in its own slice
        s = slice(h * d_head, (h + 1) * d_head)
        out, _ = attention(Q[:, s], K[:, s], V[:, s])
        heads.append(out)
    return np.concatenate(heads, axis=-1) @ Wo # concatenate heads, project back

rng = np.random.default_rng(0)
seq, d_model, n_heads = 5, 16, 4
X = rng.normal(size=(seq, d_model))
W = [rng.normal(size=(d_model, d_model)) / np.sqrt(d_model) for _ in range(4)]
out = multi_head_attention(X, *W, n_heads=n_heads)
_, w = attention(X, X, X)
print(out.shape)
print(np.round(w[1], 2))
```

```text
(5, 16)
[0.22 0.78 0.   0.   0.  ]
```

Row 1 of the weights is non-zero only for tokens 0 and 1: the causal mask works. Follow-ups to expect: batch it with an extra leading dimension, and replace the loop over heads with a reshape to (seq, n_heads, d_head).

### 1.6.3 Temperature, top-k and top-p sampling

File: [`sampling.py`](code/01_llm_basics/sampling.py)

```python
import numpy as np

def sample_next(logits, temperature=1.0, top_k=None, top_p=None, rng=np.random.default_rng()):
    if temperature == 0:                        # greedy decoding
        return int(np.argmax(logits))
    logits = np.asarray(logits, dtype=float) / temperature
    if top_k is not None:                       # keep the k highest logits
        kth = np.sort(logits)[-top_k]
        logits = np.where(logits < kth, -np.inf, logits)
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    if top_p is not None:                       # nucleus: smallest set with mass >= top_p
        order = np.argsort(probs)[::-1]
        cum = np.cumsum(probs[order])
        keep = order[: np.searchsorted(cum, top_p) + 1]
        mask = np.zeros_like(probs); mask[keep] = 1
        probs = probs * mask / (probs * mask).sum()
    return int(rng.choice(len(probs), p=probs))

logits = np.array([2.0, 1.0, 0.5, 0.1, -1.0])
for t in (0.2, 1.0, 2.0):
    p = np.exp(logits / t); p /= p.sum()
    print(f"T={t}: {np.round(p, 3)}")
rng = np.random.default_rng(42)
draws = [sample_next(logits, temperature=1.0, top_p=0.8, rng=rng) for _ in range(1000)]
print("top_p=0.8 picks:", sorted(set(draws)))
```

```text
T=0.2: [0.993 0.007 0.001 0.    0.   ]
T=1.0: [0.559 0.205 0.125 0.084 0.028]
T=2.0: [0.372 0.226 0.176 0.144 0.083]
top_p=0.8 picks: [0, 1, 2]
```

At T = 0.2 the top token gets 99.3% of the probability; at T = 2 the distribution flattens. With top-p = 0.8 the cumulative probability passes 0.8 at the third token (0.559 + 0.205 + 0.125 = 0.889), so tokens 3 and 4 are never sampled in 1,000 draws.

### 1.6.4 The KV cache gives the same output with less work

File: [`kv_cache.py`](code/01_llm_basics/kv_cache.py)

```python
import numpy as np

rng = np.random.default_rng(1)
d = 8
Wq, Wk, Wv = (rng.normal(size=(d, d)) for _ in range(3))
tokens = rng.normal(size=(6, d))               # embeddings of 6 tokens

def attend(q, K, V):
    s = K @ q / np.sqrt(d)
    w = np.exp(s - s.max()); w /= w.sum()
    return w @ V

# Without a cache: every step recomputes K and V for the whole prefix (O(n^2) projections in total)
no_cache = []
for t in range(len(tokens)):
    prefix = tokens[: t + 1]
    no_cache.append(attend(tokens[t] @ Wq, prefix @ Wk, prefix @ Wv))

# With a cache: compute K and V for the new token only, append, reuse the rest (O(n) projections)
K_cache, V_cache, cached = [], [], []
for t in range(len(tokens)):
    K_cache.append(tokens[t] @ Wk); V_cache.append(tokens[t] @ Wv)
    cached.append(attend(tokens[t] @ Wq, np.array(K_cache), np.array(V_cache)))

print("same outputs:", np.allclose(no_cache, cached))
```

```text
same outputs: True
```

### 1.6.5 Count tokens and get structured output with the Anthropic SDK

This uses the API features from Q14 and Q20: count tokens before sending, then let constrained decoding enforce a Pydantic schema. File: [`structured_output.py`](code/01_llm_basics/structured_output.py)

```python
from typing import Literal
from anthropic import Anthropic
from pydantic import BaseModel, Field, ValidationError

client = Anthropic()  # reads ANTHROPIC_API_KEY

class Ticket(BaseModel):
    category: Literal["billing", "bug", "feature_request", "other"]
    priority: Literal["low", "medium", "high"]
    summary: str = Field(description="One sentence")
    customer_email: str | None

email = "Hi, I was charged twice for my March invoice. Please fix this today. - priya@example.com"

# 1. Count input tokens before sending: for cost estimates and context-window checks
count = client.messages.count_tokens(
    model="claude-sonnet-5-5",
    messages=[{"role": "user", "content": email}],
)
print("input tokens:", count.input_tokens)

# 2. Structured output: constrained decoding guarantees the JSON matches the schema
try:
    resp = client.messages.parse(
        model="claude-sonnet-5-5",
        max_tokens=2048,      # covers the model's thinking as well as the JSON
        system="You triage customer support emails.",
        messages=[{"role": "user", "content": f"Triage this email:\n\n{email}"}],
        output_format=Ticket,
    )
except ValidationError as e:         # parse() raises this for cut-off JSON or a refusal in plain text
    raise RuntimeError("Reply does not match the schema: cut off or refused") from e
if resp.stop_reason != "end_turn":   # the JSON parsed, but the reply still ended early
    raise RuntimeError(f"Incomplete output: {resp.stop_reason}")
ticket: Ticket = resp.parsed_output
print(ticket.model_dump())
print("usage:", resp.usage.input_tokens, "in /", resp.usage.output_tokens, "out")
```

Points to mention when you present this: `parse()` turns the Pydantic model into a JSON schema and sends it in `output_config.format`; `parse()` validates the text before it returns, so cut-off JSON raises `ValidationError` and the `stop_reason` check never runs; that is why the code needs both the `except` and the check; `max_tokens` also covers the model's thinking, so a low limit can cut off a short JSON reply; the API caches the compiled grammar for up to 24 hours after its last use, so the first request with a new schema is slower; the request sets no `temperature`, so it works with API version `2026-10-21` (Q8); enum values can come back with different capitalization, so compare them case-insensitively ([Structured outputs docs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs)).

### 1.6.6 Check that a schema asks for reasoning first

A small check for Q24. It walks through a JSON schema and reports an answer field that comes before the reasoning field, or either one left optional. You could run it in CI on every schema you send to a model. File: [`schema_order.py`](code/01_llm_basics/schema_order.py), tests: [`test_schema_order.py`](code/01_llm_basics/test_schema_order.py)

```python
def find_problems(schema: dict, path: str = "$") -> list[str]:
    """Return one message for each object whose answer field comes before its reasoning field."""
    problems = []
    names = list(schema.get("properties", {}))
    answers = [n for n in names if n.lower() in ANSWER]
    reasons = [n for n in names if n.lower() in REASON]
    if answers and reasons and names.index(answers[0]) < names.index(reasons[0]):
        problems.append(f"{path}: '{answers[0]}' is written before '{reasons[0]}'")
    optional = [n for n in answers + reasons if n not in schema.get("required", [])]
    if answers and reasons and optional:
        problems.append(f"{path}: make {optional} required: optional fields can move or be left out")
    for name, child in schema.get("properties", {}).items():
        problems += find_problems(child, f"{path}.{name}")
    if isinstance(schema.get("items"), dict):
        problems += find_problems(schema["items"], f"{path}[]")
    for name, child in schema.get("$defs", {}).items():
        problems += find_problems(child, f"$defs.{name}")
    return problems
```

```text
answer first         $: 'verdict' is written before 'critique'
reasoning first      ok
optional reasoning   $: make ['critique'] required: optional fields can move or be left out
nested in a list     $.claims[]: 'label' is written before 'evidence'
extraction only      ok
```

The check goes by field names (`ANSWER` and `REASON` at the top of the file), so extend the lists with the names you use. It can't tell whether the order changes accuracy on your task. Only an eval can.

```text
$ pytest -q
4 passed
```

## 1.7 Build project

**Streaming CLI chatbot with a token counter**

1. Read user input in a loop and keep the conversation as a list of messages.
2. Stream each reply token by token to the terminal.
3. Before each request, count input tokens; when the conversation passes a budget (for example 8,000 tokens), summarize the oldest turns into one message (compaction, Q12).
4. After each reply, print input tokens, output tokens and the running cost in dollars.
5. Put the system prompt first and mark it for prompt caching; check that cache-read tokens appear in the usage from the second turn on.

Done when: you can explain every number it prints, and a 30-turn conversation never exceeds the budget.

## Teaching notes

For a lead teaching this topic to analysts and data scientists who know Python, SQL and statistics but are new to LLM internals.

### Before you start

- **Needed:** matrix multiplication and the dot product, softmax and log loss from multinomial logistic regression, and basic probability (sampling from a distribution). The 3Blue1Brown videos in [1.4](#videos) cover the linear algebra visually.
- **Useful bridge:** the last layer of an LLM is a multinomial logistic regression over the vocabulary. The hidden state is the feature vector, each vocabulary token is a class, the logits are the linear scores, and pretraining minimises the same log loss. Everything before that layer learns the features.
- **Not needed yet:** backpropagation details, GPU programming, or RL. Topics 8 and 9 build on this one for serving and training.

### Common misconceptions

| Belief | What is true | Where |
| --- | --- | --- |
| A token is a word | Tokens are subwords produced by BPE; the ratio of words to tokens depends on the language and the tokenizer, and changes between model families | [1.6.1](#161-train-a-bpe-tokenizer-from-scratch), Q1 |
| Temperature 0 gives the same answer every time | Batching with other traffic changes the order of floating-point additions, which can flip close tokens; and the Claude API no longer accepts sampling parameters at all | Q8 |
| The model remembers the conversation | The API is stateless. Every turn resends the whole history, and you pay for those input tokens again each turn (prompt caching lowers the cost, not the count) | Q12, Q21, [1.7](#17-build-project) |
| A longer context window means the model uses all of it equally well | Information in the middle of a long context is used less reliably, and every token adds cost and latency | Q12 |
| Structured output guarantees correct answers | It guarantees the JSON shape only. Values can still be wrong, a `max_tokens` cut-off or a refusal can break the shape, and enum values can come back with different capitalisation | Q14, [1.6.5](#165-count-tokens-and-get-structured-output-with-the-anthropic-sdk) |
| Asking for JSON never affects the answer | It can lower accuracy on reasoning tasks when the answer field comes first. Put the reasoning first and compare on your eval set | Q24, [1.6.6](#166-check-that-a-schema-asks-for-reasoning-first) |
| The model runs the tools it calls | The model only outputs a tool name and arguments. Your code runs the tool, so your code owns validation and permissions | Q15 |

### The hardest idea, explained

**Why decode is limited by memory bandwidth, and what follows from it.** Juniors usually assume a GPU is slow at generating text because the arithmetic is heavy. For one request at a time it isn't; the time goes to reading weights from memory.

To produce one token, the model multiplies the current token's vector by every weight matrix in the network, so every weight has to be read from GPU memory once per token. Llama 3 8B in fp16 has about 8.03 billion parameters at 2 bytes each, which is 16.06 GB. An H100 SXM reads memory at 3.35 TB/s ([NVIDIA spec](https://www.nvidia.com/en-us/data-center/h100/)). So one decode step needs at least 16.06 GB ÷ 3.35 TB/s = 4.8 ms, a ceiling of about 209 tokens per second for a single request, however many arithmetic units the GPU has. The arithmetic per weight read is tiny: one multiply and one add.

A teaching analogy: a librarian must walk the whole library (read all the weights) to answer each question. Answering one question per walk wastes the walk. Carrying 32 questions on the same walk costs almost the same time and answers 32. That is batching: with 32 requests in a batch, each weight read serves 32 tokens, and throughput rises close to 32 times until compute or memory runs out.

What runs out is memory for the KV cache. The 8B model's weights take 16 GB of the H100's 80 GB, leaving about 64 GB. At 128 KiB per token ([1.3](#13-core-formulas)), one 8,192-token sequence needs 1 GiB, so only about 59 such sequences fit at once. Long contexts therefore cut the batch size, which cuts throughput, which raises cost per token.

Prefill is different: the prompt's tokens are processed together, so one read of the weights serves every prompt token, and the GPU's arithmetic units become the limit (compute-bound). This explains four facts in this topic: output tokens cost about 5 times input tokens (Q11); TTFT and tokens per second are separate metrics; GQA, which shrinks the KV cache, raises throughput (Q4); and serving systems in topic 8 spend most of their effort on KV-cache memory.

### Exercises

**1. By hand: KV cache for a larger model.** Llama 3 70B has 80 layers, 8 KV heads and a head size of 128 (model dimension 8,192 ÷ 64 query heads), per Table 3 of the [Llama 3 paper](https://arxiv.org/abs/2407.21783). In fp16, how much KV cache does one 32,768-token sequence need? How much memory do the weights alone need, and what does that mean for serving it on 80 GB GPUs?

<details>
<summary>Answer</summary>

Per token: 2 × 80 × 8 × 128 × 2 bytes = 327,680 bytes = 320 KiB. For 32,768 tokens: 327,680 × 32,768 = 10 GiB per sequence. The weights are about 70.6 billion × 2 bytes ≈ 141 GB, so they don't fit on one 80 GB GPU: the model needs at least 2 GPUs for the weights (tensor parallelism, topic 8), plus 10 GiB for every long sequence in the batch. Without GQA (64 KV heads instead of 8) the cache would be 8 times larger, 80 GiB per sequence.

</details>

**2. Change a script: temperature and the nucleus.** In [`sampling.py`](code/01_llm_basics/sampling.py), the last line samples 1,000 tokens with `temperature=1.0, top_p=0.8` and picks tokens 0, 1 and 2. Before running anything, predict which tokens are picked with (a) `temperature=2.0, top_p=0.8` and (b) `temperature=1.0, top_p=0.5`. Use the T = 2.0 row of the printed output. Then change the call and run it.

<details>
<summary>Answer</summary>

(a) At T = 2.0 the probabilities are 0.372, 0.226, 0.176, 0.144, 0.083. The running total is 0.372, 0.597, 0.773, 0.917: it first reaches 0.8 at the fourth token, so tokens 0 to 3 are kept. (b) At T = 1.0 the top token alone has 0.559, which is already at least 0.5, so only token 0 is kept and sampling becomes greedy. Run on 20 Dec 2026 with `rng = np.random.default_rng(42)` reset before each run:

```text
T=1.0, top_p=0.8: picks [0, 1, 2] counts [627, 240, 133]
T=2.0, top_p=0.8: picks [0, 1, 2, 3] counts [406, 244, 191, 159]
T=1.0, top_p=0.5: picks [0] counts [1000]
```

The lesson: temperature is applied before top-p, so raising the temperature flattens the distribution and widens the nucleus. The two settings interact, which is why Q9 says to tune one of them.

</details>

**3. Design: an audit wants identical answers.** A compliance team asks that the ticket classifier from [1.6.5](#165-count-tokens-and-get-structured-output-with-the-anthropic-sdk) give the same answer every time for the same email, "so we can reproduce any decision". The classifier runs on the Claude API. What do you tell them, and what do you build?

<details>
<summary>Answer</summary>

Explain that bit-identical outputs can't be promised: the Claude API doesn't accept `temperature`, and even at temperature 0 elsewhere, batching makes outputs vary (Q8). Reproducibility comes from recording, not from re-running. Build: (1) log every decision with the exact model ID, the full prompt, the schema and the raw response, so any decision can be shown as it was made; (2) pin the model ID and change it only through a tested migration (topic 8, model pinning); (3) measure consistency with an eval set: run each case several times and report the agreement rate per category, with a target such as 98%; (4) for cases where runs disagree, route to a human or to a rule, and keep that rate visible. If they need a decision function that is fully deterministic, the alternative is a classifier they train and host themselves (topic 9), with its own accuracy trade-off.

</details>

### How to check understanding

Ask these in a 1:1. A good answer includes the points listed.

1. **"Our bill doubled after we lengthened the system prompt. Why, and what would you change?"** Input tokens are billed on every request, including the resent history; the system prompt is part of every one. Changes: prompt caching with the static part first (Q21), a shorter prompt, and a cost estimate using the Q20 formula before the next change.
2. **"Why is generating 500 tokens slower than reading a 5,000-token prompt?"** Prefill processes the prompt in parallel and is compute-bound; decode is one token per step and limited by reading weights and the KV cache from memory. They should mention TTFT vs tokens per second.
3. **"Walk me through what happens to the word 'unbelievable' from the moment the request arrives to the moment the next token is chosen."** Tokenization into subwords, embedding lookup, RoPE inside attention, N blocks of attention and feed-forward, logits for the last position only, temperature and top-p, sampling, and the KV cache for the next step. Missing steps show where to send them back to [1.1](#11-how-one-request-flows-through-the-model).

---

[← Back to contents](README.md) · Next: [2. RAG and retrieval metrics →](02-rag-and-retrieval-metrics.md)
