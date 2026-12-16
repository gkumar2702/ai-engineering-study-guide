# 9. Fine-tuning

Fine-tuning changes a model's weights by training it on your examples. It is the right tool when prompting and retrieval can't get the behaviour you need: a fixed output format, a style, a narrow task done cheaply by a small model, or preferences that are easier to show than to describe. It is the wrong tool for teaching facts that change. This topic covers when to fine-tune, the methods (supervised fine-tuning, LoRA, QLoRA, preference tuning with RLHF and DPO, distillation), the data work that decides most of the outcome, and how to evaluate and serve the result.

[← Back to contents](README.md) · Previous: [← 8. Deployment](08-deployment.md) · Next: [10. Backend →](10-backend.md)

## Contents

- [9.1 Prompting, RAG or fine-tuning](#91-prompting-rag-or-fine-tuning)
- [9.2 The fine-tuning methods](#92-the-fine-tuning-methods)
- [9.3 Key concepts](#93-key-concepts)
- [9.4 LoRA and QLoRA](#94-lora-and-qlora)
- [9.5 Data, including synthetic data](#95-data-including-synthetic-data)
- [9.6 Preference tuning: RLHF, DPO and related methods](#96-preference-tuning-rlhf-dpo-and-related-methods)
- [9.7 Evaluating and serving a fine-tuned model](#97-evaluating-and-serving-a-fine-tuned-model)
- [9.8 Read and watch](#98-read-and-watch)
  - [Videos](#videos)
  - [MOOCs (full online courses)](#moocs-full-online-courses)
  - [Courses, repositories and interactive tools](#courses-repositories-and-interactive-tools)
  - [Practice questions online](#practice-questions-online)
- [9.9 Interview Q&A](#99-interview-qa)
  - [When to fine-tune](#when-to-fine-tune) (Q1–Q4)
  - [LoRA and QLoRA](#lora-and-qlora) (Q5–Q10)
  - [Data](#data) (Q11–Q15)
  - [Preference tuning](#preference-tuning) (Q16–Q20)
  - [Evaluation and operations](#evaluation-and-operations) (Q21–Q25)
  - [Distillation disputes](#distillation-disputes) (Q26–Q27)
- [9.10 Code](#910-code)
- [9.11 Build project](#911-build-project)

---

## 9.1 Prompting, RAG or fine-tuning

| Need | Use | Why |
| --- | --- | --- |
| Facts that change, private documents, citations | RAG | Updating an index is cheap; fine-tuning doesn't reliably add knowledge ([Ovadia et al.](https://arxiv.org/abs/2312.05934): RAG consistently beat unsupervised fine-tuning for knowledge) |
| A behaviour you can describe in instructions | Prompting | Fastest to change and test |
| A strict format, tone or style that prompts don't hold reliably | Fine-tuning (SFT) | Examples teach form better than descriptions ("fine-tuning is for form, not facts") |
| A narrow, high-volume task at lower cost or latency | Fine-tune a small model, often by distillation from a large one | A fine-tuned small model can match a large one on one task |
| Preferences that are easier to compare than to write down | Preference tuning (DPO, RLHF) | Learns from "A is better than B" |
| Tasks with checkable answers (code, math) | Reinforcement learning with verifiable rewards | Rewards come from tests or checkers instead of labels |
| Long prompts with many examples on every call | Fine-tuning, or prompt caching first | Moves the examples into the weights; caching may be enough ([topic 5](05-design-patterns.md#54-caching)) |

Order of attempts: prompt engineering with evals, then RAG for knowledge, then fine-tuning for behaviour that still falls short. They combine: a fine-tuned model can still use retrieval. Fine-tune only with an eval set that shows the gap and will show whether training closed it ([topic 4](04-evals.md)).

## 9.2 The fine-tuning methods

```mermaid
flowchart LR
    PT[Pre-trained<br/>base model] -->|continued pre-training<br/>on domain text| CPT[Domain base model]
    PT -->|SFT on prompt and response pairs| SFT[Instruction-tuned model]
    CPT --> SFT
    SFT -->|preference pairs:<br/>RLHF or DPO| PREF[Aligned model]
    SFT -->|rewards from checkers:<br/>RL such as GRPO| RL[Reasoning-tuned model]
    BIG[Large teacher model] -->|generates training data<br/>or soft labels| DIST[Distilled small model]
```

| Method | Data | What it changes |
| --- | --- | --- |
| Continued pre-training | Unlabelled domain text (millions to billions of tokens) | Vocabulary and style of a domain; some knowledge, poorly controlled |
| Supervised fine-tuning (SFT) | Prompt and response pairs (hundreds to hundreds of thousands) | Format, style, task behaviour |
| Preference tuning (RLHF, DPO, KTO, ORPO) | Pairs of better and worse responses, or thumbs up and down | Which of several plausible responses the model prefers |
| Reinforcement learning with verifiable rewards (GRPO, PPO) | Prompts plus a checker (unit tests, exact answers) | Multi-step reasoning on checkable tasks |
| Distillation | Outputs (or token probabilities) of a stronger model | Moves a large model's behaviour on a task into a small model |

Full fine-tuning updates every weight. Parameter-efficient fine-tuning (PEFT) freezes the model and trains a small number of new weights: LoRA is the most used.

## 9.3 Key concepts

| Concept | What it is | What interviewers check |
| --- | --- | --- |
| Fine-tuning vs RAG vs prompting | Weights vs retrieved context vs instructions | Form vs facts; cost of each change |
| Supervised fine-tuning (SFT) | Next-token training on prompt and response pairs | Loss masking, chat templates, epochs |
| Loss masking | Computing the loss only on response tokens, not the prompt | Otherwise the model learns to generate prompts |
| Chat template | The model's exact format for roles and turns, with special tokens | Training and serving must use the same template |
| Full fine-tuning | Training all weights | Memory: about 16 bytes per parameter with Adam in mixed precision |
| PEFT | Training a small set of added or selected weights | LoRA, adapters, prompt tuning |
| LoRA | Frozen weight W plus a trainable low-rank update B A | Rank, alpha, target layers, learning rate |
| QLoRA | LoRA on a base model stored in 4-bit NF4 | 70B fine-tuning on one 48 GB GPU |
| NF4 | 4-bit format with levels at quantiles of a normal distribution | Why better than even spacing for weights |
| Merging adapters | Folding B A into W for serving | No extra latency; one model per adapter |
| Multi-LoRA serving | One base model serving many adapters per request | Many customers or tasks on one GPU |
| Catastrophic forgetting | Losing general ability while learning the new task | Measure on general evals; LoRA forgets less |
| Overfitting | Memorizing training examples instead of learning the task | Held-out eval with different phrasings; fewer epochs |
| Synthetic data | Training examples generated by a model or templates | Diversity, correctness, deduplication, model collapse |
| Distillation | Training a small model on a large model's outputs | Provider terms; quality ceiling |
| Data contamination | Eval examples (or near copies) in the training data | Inflated scores |
| RLHF | Reward model trained on preferences, then RL (PPO) against it with a KL penalty | Why it's complex and unstable |
| DPO | Preference tuning with a classification-style loss and no reward model or RL loop | The loss, beta, reference model |
| KTO, ORPO, SimPO | DPO variants: unpaired thumbs data; no reference model; length-normalized | When to use each |
| GRPO | RL that scores a group of sampled answers against each other, without a value model | Reasoning models; verifiable rewards |
| Reward hacking | Optimizing the reward signal in ways that don't improve real quality | Verbose answers, gaming checkers |
| Hyperparameters | Learning rate, epochs, batch size, LoRA rank and alpha | LoRA's best learning rate is about 10× full fine-tuning's |
| Evaluation after fine-tuning | Task evals, general evals, safety evals, side-by-side with the base | Regression on things you didn't train for |
| Provider fine-tuning | Fine-tuning a hosted model through a provider's service | Available models, data terms, cost |

## 9.4 LoRA and QLoRA

**LoRA** ([Hu et al., 2021](https://arxiv.org/abs/2106.09685)) keeps a weight matrix W (d_out × d_in) frozen and adds a trainable update of rank r:

```math
h = W x + \frac{\alpha}{r} B A x, \qquad A \in \mathbb{R}^{r \times d_{in}},\ B \in \mathbb{R}^{d_{out} \times r},\ r \ll \min(d_{in}, d_{out})
```

B starts at zero, so training starts exactly from the base model. Trainable parameters per matrix drop from d_out × d_in to r × (d_in + d_out): for a 4096 × 4096 matrix at r = 16, from 16.8M to 131k. The paper reports, for GPT-3 175B, 10,000 times fewer trainable parameters and 3 times less GPU memory than full fine-tuning with Adam, with similar quality. After training, B A can be added into W, so the merged model runs at the same speed as the base.

| Hyperparameter | Typical values | Notes |
| --- | --- | --- |
| Rank r | 8–64 | Higher for harder tasks and bigger datasets; more capacity, more memory |
| Alpha | Often r or 2r | Scales the update; changing alpha is similar to changing the learning rate |
| Target layers | All linear layers (attention and MLP) | [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/) found attention-only LoRA underperforms, even at matched parameter count |
| Learning rate | About 10× the full fine-tuning rate (often 1e-4 to 2e-4 for 7B models) | The same post found the best LoRA learning rate about 10 times higher than full fine-tuning's |
| Epochs | 1–3 | More epochs on small data overfit |
| Dropout | 0–0.1 | On the adapter input |

**QLoRA** ([Dettmers et al., 2023](https://arxiv.org/abs/2305.14314)) stores the frozen base model in 4-bit and trains LoRA adapters in 16-bit, back-propagating through the dequantized weights. Its three additions: the NF4 data type, whose 16 levels sit at quantiles of a normal distribution (pre-trained weights are roughly normal, so each level is used about equally often); double quantization, which quantizes the per-block scales themselves; and paged optimizers, which move optimizer states to CPU memory during memory spikes. The paper fine-tuned a 65B model on one 48 GB GPU while matching 16-bit fine-tuning on its benchmarks.

Memory for weights, gradients and optimizer states ([9.10.4](#9104-fine-tuning-memory)); activations come on top and depend on batch size and sequence length (gradient checkpointing trades compute for less activation memory):

| Model | Full fine-tuning | LoRA r = 16 | QLoRA r = 16 |
| --- | --- | --- | --- |
| Llama 3.1 8B | 128.5 GB | 16.7 GB | 4.8 GB |
| Llama 3.1 70B | 1,130 GB | 144.5 GB | 39.7 GB |

Variants: [DoRA](https://arxiv.org/abs/2402.09353) splits each weight into a magnitude and a direction and applies LoRA to the direction. [LoRA Learns Less and Forgets Less](https://arxiv.org/abs/2405.09673) found that LoRA underperforms full fine-tuning on large programming and math datasets but keeps more of the base model's other abilities.

## 9.5 Data, including synthetic data

Data decides most of the result. [LIMA](https://arxiv.org/abs/2305.11206) fine-tuned a 65B model on 1,000 carefully chosen examples and got strong instruction following, which shows how much quality matters relative to quantity for format and style.

| Step | What to do |
| --- | --- |
| Define the task and the eval first | Held-out examples that look like production, ideally with different phrasings and sources from training |
| Collect | Real logs (with consent and PII handling), expert-written examples, corrected model outputs |
| Format | The model's chat template; system prompt as used in production; loss on the assistant turns only |
| Clean | Remove duplicates and near-duplicates, wrong labels, truncated or unsafe outputs; check label balance |
| Check for leaks | No eval examples or near copies in training (contamination check by embedding similarity) |
| Size | Hundreds of good examples for format and style; thousands or more for harder tasks; check the learning curve by training on 25%, 50%, 100% |

**Synthetic data** fills gaps when real data is scarce: templates with variation ([9.10.1](#9101-synthetic-data-with-quality-checks)), a strong model writing examples from seed tasks ([Self-Instruct](https://arxiv.org/abs/2212.10560)), a strong model answering real prompts (distillation), or textbook-style generated data ([phi-1](https://arxiv.org/abs/2306.11644)). Risks and checks:
- **Diversity:** generated data repeats itself; vary seeds, personas, difficulty and phrasing, and deduplicate by embedding similarity.
- **Correctness:** verify with code (does the JSON parse, does the SQL run, do tests pass), a judge, or human review of a sample.
- **Bugs introduced by the generator:** in 9.10.1, `str.capitalize()` lowercased order ids in some messages while the labels kept them uppercase; a test now checks that every labelled id appears in its text.
- **Model collapse:** training repeatedly on model-generated data narrows the distribution and loses rare cases ([Shumailov et al.](https://arxiv.org/abs/2305.17493)); keep real data in the mix.
- **Terms of use:** some providers' terms restrict using outputs to train competing models; check before distilling.

### Distillation in the news: the 2026 dispute

Distillation itself is routine: labs distil their own large models into the smaller, cheaper ones they sell. The 2026 dispute is about distilling a competitor's model through its API, against its terms, using accounts set up to get around access restrictions. US labs and the US government say Chinese labs did this at scale; China rejects the claim.

| Date | What happened | Source |
| --- | --- | --- |
| Jan 2025 | DeepSeek releases R1, with results close to top US models from far fewer chips. OpenAI later said it began looking into distillation by DeepSeek at this point | [Rest of World](https://restofworld.org/2026/openai-deepseek-distillation-dispute-us-china/) |
| 12 Feb 2026 | OpenAI's memo to the US House Select Committee on China says DeepSeek staff reached its models through "obfuscated third-party routers" and wrote code to collect outputs for distillation | [Rest of World](https://restofworld.org/2026/openai-deepseek-distillation-dispute-us-china/) |
| 23 Feb 2026 | Anthropic reports that DeepSeek, Moonshot and MiniMax generated over 16 million exchanges with Claude through about 24,000 fraudulent accounts, aimed at agentic reasoning, tool use and coding. DeepSeek's prompts asked Claude to write out the reasoning behind finished answers (chain-of-thought training data) and to grade answers against rubrics (Claude as a reward model). MiniMax moved nearly half its traffic to a new Claude model within 24 hours of its release | [Anthropic: Detecting and preventing distillation attacks](https://www.anthropic.com/news/detecting-and-preventing-distillation-attacks) |
| 8 Sep 2026 | A US advisory from the NSA, CISA and partner agencies (AA26-251A) names six companies: DeepSeek, Moonshot AI, Alibaba, MiniMax, StepFun and Z.AI. It lists the US models each distilled and the capabilities taken, and recommends that US labs detect anomalous prompts, accounts and networks; subtly alter responses to suspected distillation so they are worth less as training data; and share intelligence across model providers, cloud platforms and API resellers | [CISA advisory AA26-251A](https://www.cisa.gov/news-events/cybersecurity-advisories/aa26-251a) |
| 10 Sep 2026 | China's Ministry of Commerce says the claims lack factual and legal grounds, calls distillation a neutral technique used worldwide, including by US firms, and warns it will respond if the US acts against Chinese AI companies | [South China Morning Post](https://www.scmp.com/economy/article/3367001/china-rejects-us-claims-industrial-scale-ai-model-distillation-warns-retaliation) |
| 18 Sep 2026 | Cohere's CEO Aidan Gomez says some distillation happened but Chinese labs also built strong capability of their own: distillation can close a gap, but "you can't copy or distill to better". A former White House AI adviser, Sriram Krishnan, says it is unclear how much distillation adds | [CNBC](https://www.cnbc.com/2026/09/18/china-ai-progress-distillation-tech-download.html) |

**How a provider tells distillation from normal use.** One prompt looks harmless; the pattern gives it away. From Anthropic's report and the advisory:
- **Volume on a narrow target:** tens of thousands of requests on the same few capabilities, instead of the spread of topics real users have.
- **Templates:** the same prompt structure with the slots changed, sent over and over.
- **Training-data requests:** prompts that ask for step-by-step reasoning behind an answer, or ask the model to grade answers against a rubric.
- **Coordination:** hundreds or thousands of accounts with shared payment methods, matching timing and request metadata, often through resellers that mix this traffic with legitimate customers' requests ("hydra clusters": when one account is banned, another takes its place).

Responses: classifiers and behavioural fingerprints on API traffic, stricter verification for the account types most abused (education, research and startup programmes), sharing indicators with other labs and cloud providers, and changing outputs for suspected distillers so they are less useful for training. [9.10.7](#9107-flagging-accounts-that-look-like-a-distillation-campaign) builds a small detector, and Q26–Q27 cover the interview questions.

## 9.6 Preference tuning: RLHF, DPO and related methods

**RLHF** ([InstructGPT](https://arxiv.org/abs/2203.02155)): SFT on demonstrations, then a reward model trained on human rankings of outputs, then reinforcement learning (PPO) to maximize that reward with a KL penalty that keeps the model close to the SFT model. Labelers preferred outputs of the 1.3B InstructGPT model to those of 175B GPT-3. RLHF needs four models in memory (policy, reference, reward, value) and careful tuning.

**DPO** ([Rafailov et al., 2023](https://arxiv.org/abs/2305.18290)) shows that the same objective can be optimized directly from preference pairs with a classification-style loss, without a reward model or sampling during training:

```math
\mathcal{L}_{\text{DPO}} = -\log \sigma\!\left(\beta \left[ \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right]\right)
```

where y_w is the preferred (chosen) response, y_l the rejected one, π_ref the frozen starting model (usually the SFT model), and β controls how far the policy may move from it. The term β log(π_θ / π_ref) acts as an implicit reward. In practice:
- DPO starts from an SFT model and uses it as the reference.
- It often lowers the probability of both responses, the rejected one more. In [9.10.3](#9103-dpo-after-sft), the chosen replies' log-probability barely moved while the rejected ones fell by 24 to 93.
- Smaller β allows more movement and more drift from the reference.
- Preference data can reward length: if chosen answers are usually longer, the model learns to be verbose.

Related methods: [KTO](https://arxiv.org/abs/2402.01306) learns from unpaired good and bad examples (thumbs up and down); [ORPO](https://arxiv.org/abs/2403.07691) combines SFT and preference tuning without a reference model; [GRPO](https://arxiv.org/abs/2402.03300) samples a group of answers per prompt, scores them with a reward (often a checker), and uses each answer's reward relative to the group average, which removes PPO's value model; it is used to train reasoning models on math and code.

## 9.7 Evaluating and serving a fine-tuned model

**Evaluate** against the base model and the best prompted alternative, on:
- the task eval with held-out phrasings and sources (9.10.2 used templates never seen in training);
- general ability, to catch forgetting (perplexity on unrelated text, a general benchmark, or your other product tasks);
- safety and refusal behaviour, which fine-tuning can weaken even with harmless data;
- format validity and length;
- side-by-side judgments on real prompts ([topic 4](04-evals.md)).

**Serve:**
- **Merge** the adapter into the base weights for one model with no extra latency.
- **Keep adapters separate** to serve many fine-tunes from one base model. vLLM loads several LoRA adapters and picks one per request ([multi-LoRA docs](https://github.com/vllm-project/vllm/blob/main/docs/features/lora.md)), so 50 customer-specific adapters can share one GPU.
- **Version** the base model, adapter, data snapshot, training config and eval results together ([topic 8](08-deployment.md#88-releasing-models-safely)).
- **Re-train** when the base model is upgraded: adapters are tied to the base model they were trained on.
- **Release** through shadow traffic and a canary like any other model change.

## 9.8 Read and watch

| Source | What you get from it |
| --- | --- |
| [LoRA](https://arxiv.org/abs/2106.09685) and [QLoRA](https://arxiv.org/abs/2305.14314) | The two papers behind most fine-tuning in practice |
| [Thinking Machines: LoRA Without Regret](https://thinkingmachines.ai/blog/lora/) | When LoRA matches full fine-tuning, which layers to target, learning rates |
| [LoRA Learns Less and Forgets Less](https://arxiv.org/abs/2405.09673) | The trade-off between learning the new task and keeping old abilities |
| [Sebastian Raschka: Practical tips for fine-tuning LLMs using LoRA](https://magazine.sebastianraschka.com/p/practical-tips-for-finetuning-llms) | Experiments on rank, alpha, epochs and data |
| [Anyscale: Fine-tuning is for form, not facts](https://www.anyscale.com/blog/fine-tuning-is-for-form-not-facts) and [Fine-tuning or retrieval?](https://arxiv.org/abs/2312.05934) | Why fine-tuning is a poor way to add knowledge |
| [InstructGPT](https://arxiv.org/abs/2203.02155), [DPO](https://arxiv.org/abs/2305.18290), [KTO](https://arxiv.org/abs/2402.01306), [ORPO](https://arxiv.org/abs/2403.07691), [DeepSeekMath (GRPO)](https://arxiv.org/abs/2402.03300) | RLHF and its successors |
| [LIMA](https://arxiv.org/abs/2305.11206), [Self-Instruct](https://arxiv.org/abs/2212.10560), [phi-1: Textbooks are all you need](https://arxiv.org/abs/2306.11644), [The curse of recursion](https://arxiv.org/abs/2305.17493) | Data quality, synthetic data, model collapse |
| [Distilling the knowledge in a neural network](https://arxiv.org/abs/1503.02531) | The original distillation paper |
| [Anthropic: Detecting and preventing distillation attacks](https://www.anthropic.com/news/detecting-and-preventing-distillation-attacks) and [CISA advisory AA26-251A](https://www.cisa.gov/news-events/cybersecurity-advisories/aa26-251a) | How distillation campaigns against model APIs work and how providers detect them; the 2026 dispute in [9.5](#distillation-in-the-news-the-2026-dispute) |
| [Hugging Face PEFT](https://huggingface.co/docs/peft/index), [TRL](https://huggingface.co/docs/trl/index) ([SFT](https://huggingface.co/docs/trl/sft_trainer), [DPO](https://huggingface.co/docs/trl/dpo_trainer)), [chat templates](https://huggingface.co/docs/transformers/main/en/chat_templating) | The libraries used in 9.10.6 |
| [Unsloth](https://github.com/unslothai/unsloth), [Axolotl](https://github.com/axolotl-ai-cloud/axolotl) | Fine-tuning tools with memory and speed optimizations and config-driven training |
| [vLLM multi-LoRA serving](https://github.com/vllm-project/vllm/blob/main/docs/features/lora.md) | Serving many adapters on one base model |

Everything below is free to use. Lengths and upload dates come from YouTube; repositories were checked on GitHub (stars, last update, not archived) on 13 Dec 2026.

### Videos

| Video | Length | What it covers |
| --- | --- | --- |
| [Edward Hu: What is LoRA, explained by the inventor](https://www.youtube.com/watch?v=DhRoTONcyZE) (2024) | 7 min | Why LoRA was invented and how it works. Watch this first. |
| [Mark Hennings: LoRA and QLoRA fine-tuning explained](https://www.youtube.com/watch?v=t1caDsMzWBk) (2023) | 15 min | LoRA versus full fine-tuning, what QLoRA adds, and how to set rank, alpha and dropout ([9.4](#94-lora-and-qlora)) |
| [Umar Jamil: LoRA explained visually, with PyTorch code from scratch](https://www.youtube.com/watch?v=PXWYUTMt-AU) (2023) | 27 min | The maths of low-rank updates and an implementation from scratch |
| [Shaw Talebi: Fine-tuning LLMs, with example code](https://www.youtube.com/watch?v=eC6Hd1hFvos) (2023) | 28 min | When to fine-tune and a worked fine-tuning example in Python |
| [Shaw Talebi: QLoRA, fine-tune an LLM on a single GPU](https://www.youtube.com/watch?v=XpoKB3usmKc) (2024) | 37 min | QLoRA on Mistral-7B-Instruct to build a comment responder, in code |
| [Andrej Karpathy: State of GPT](https://www.youtube.com/watch?v=bZQun8Y4L2A) (2023) | 43 min | The training pipeline of an assistant (tokenization, pretraining, supervised fine-tuning, RLHF) and how to use the result |
| [StatQuest: RLHF, clearly explained](https://www.youtube.com/watch?v=qPN_XZcJf_s) (2025) | 18 min | Why pretraining is not enough, and how SFT and RLHF fix it ([9.6](#96-preference-tuning-rlhf-dpo-and-related-methods)) |
| [Luis Serrano: Direct Preference Optimization](https://www.youtube.com/watch?v=k2pD3k1485A) (2024) | 21 min | DPO trains on preference pairs directly, without a reward model or reinforcement learning |
| [Umar Jamil: DPO explained](https://www.youtube.com/watch?v=hvGa5Mba4c8) (2024) | 49 min | The Bradley-Terry model, log probabilities and the derivation of the DPO loss |
| [Stanford CS234: Guest lecture on DPO by its authors](https://www.youtube.com/watch?v=Q7rl8ovBWwQ) (2024) | 1 h 19 min | Rafael Rafailov, Archit Sharma and Eric Mitchell on DPO and offline RL |

### MOOCs (full online courses)

Full courses with a syllabus and a sequence of lectures, from universities and course platforms. The lectures and materials are free unless the row says otherwise. Checked on 14 Dec 2026.

| Course | Format and cost | What it covers |
| --- | --- | --- |
| [DeepLearning.AI and AWS: Generative AI with Large Language Models](https://www.coursera.org/learn/generative-ai-with-llms) | Coursera. Not free by default: enrolling starts a free trial or needs Coursera Plus. Some courses also offer "Full Course, No Certificate" on the enrol page, so check there first. 3 modules | Instruction fine-tuning, parameter-efficient fine-tuning (LoRA and soft prompts), and RLHF with reward models and reward hacking, at an introductory level. The labs fine-tune FLAN-T5, first with supervision and then with reinforcement learning |
| [Stanford CS329H: Machine Learning from Human Preferences](https://web.stanford.edu/class/cs329h/) and its free book, [mlhp.stanford.edu](https://mlhp.stanford.edu/) | Free slides and book; lecture videos are not public | The theory behind preference tuning: choice models, learning to predict choices, RLHF and DPO, and preference aggregation |
| [Hugging Face: Deep Reinforcement Learning Course](https://huggingface.co/learn/deep-rl-course) | Free, with a free certificate | Reinforcement learning from the basics to policy gradients and PPO, the background needed for RLHF, PPO and GRPO in this topic |
| [Kaggle and Google: 5-Day Gen AI Intensive](https://www.kaggle.com/learn-guide/5-day-genai) | Free and self-paced; needs a Kaggle account. Whitepapers, codelabs and livestream recordings | Use the domain-specific LLMs day: when and how models are adapted to a domain |

### Courses, repositories and interactive tools

| Resource | What you get from it |
| --- | --- |
| [Hugging Face LLM Course: chapter 11, Supervised fine-tuning](https://huggingface.co/learn/llm-course/chapter11/1) and [chapter 12, Open R1 for students](https://huggingface.co/learn/llm-course/chapter12/1) | Chat templates, SFT with TRL, [LoRA](https://huggingface.co/learn/llm-course/chapter11/4), evaluation and an end-of-chapter exam, then reinforcement learning for reasoning with GRPO |
| [huggingface/smol-course](https://github.com/huggingface/smol-course) | A free course on small models: instruction tuning, evaluation, preference alignment with DPO, vision-language models, reinforcement learning and synthetic data |
| [rasbt/LLMs-from-scratch: chapter 7](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch07) and [preference tuning with DPO](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch07/04_preference-tuning-with-dpo) | Instruction fine-tuning and DPO written in plain PyTorch, with dataset generation and model evaluation |
| [DeepLearning.AI: Post-training of LLMs](https://www.deeplearning.ai/short-courses/post-training-of-llms/) | Short course, free to enrol (the certificate needs a paid plan): when to use SFT, DPO or online RL, how to curate the data for each, and running all three on a small model |
| [DeepLearning.AI: Reinforcement Learning From Human Feedback](https://www.deeplearning.ai/short-courses/reinforcement-learning-from-human-feedback/) and [Finetuning Large Language Models](https://www.deeplearning.ai/short-courses/finetuning-large-language-models/) | Short course, free to enrol (the certificate needs a paid plan): RLHF datasets and tuning Llama 2 with RLHF, and the basics of fine-tuning versus prompting |
| [unslothai/notebooks](https://github.com/unslothai/notebooks) and the [Unsloth docs](https://unsloth.ai/docs) | 250+ free notebooks for fine-tuning and RL on text, vision, audio, embedding and speech models, sized for one GPU |
| [huggingface/alignment-handbook](https://github.com/huggingface/alignment-handbook) | Recipes for training models with human and AI preferences (SFT, DPO and others) with TRL |

### Practice questions online

Answer each question out loud before reading the answer, then compare it with [9.9](#99-interview-qa).

| Source | Questions for this topic | Answers |
| --- | --- | --- |
| [AI Engineer Interview Questions: fine-tuning and alignment](https://github.com/ombharatiya/AI-Engineer-Interview-Questions/tree/main/05-fine-tuning-and-alignment) | A crash course followed by 61 questions | In the repository |
| [KalyanKS-NLP: LLM Interview Questions and Answers Hub](https://github.com/KalyanKS-NLP/LLM-Interview-Questions-and-Answers-Hub) | The questions on fine-tuning, PEFT, LoRA, RLHF and DPO | In the repository |
| [AI Engineer Interview Questions: coding challenges](https://github.com/ombharatiya/AI-Engineer-Interview-Questions/tree/main/12-coding-challenges) | Implement it yourself in NumPy, then run the tests: LoRA adapter | A reference solution and tests in each file |
| [AI Engineering Interview Questions (Amit Shekhar): fine-tuning and model adaptation](https://github.com/amitshekhariitbhu/ai-engineering-interview-questions#fine-tuning-and-model-adaptation) | 34 questions | Some questions link to an answer on the author's blog or YouTube channel; the rest have no answer (26 of 34) |
| [LLMInterviewQuestions: supervised fine-tuning](https://github.com/llmgenai/LLMInterviewQuestions#supervised-fine-tuning-of-llm) and [preference alignment](https://github.com/llmgenai/LLMInterviewQuestions#preference-alignment-rlhfdpo) | Question lists collected from interviews | Questions only; the answers are in a paid course |

## 9.9 Interview Q&A

Answer each question out loud before opening it.

### When to fine-tune

<details>
<summary><b>Q1. When do you fine-tune instead of using RAG or prompting?</b></summary>

Fine-tune for behaviour that prompting can't make reliable: a strict output format, a consistent tone, a narrow task done by a cheaper and faster small model, or preferences that are easier to show than describe. Use RAG for knowledge, especially facts that change or need citations, because updating an index is cheap and fine-tuning doesn't reliably add facts. Use prompting first for everything, because it is fastest to iterate. Fine-tune only when an eval shows a gap that prompting and RAG didn't close, and keep that eval to check the result.

</details>

<details>
<summary><b>Q2. Can you teach a model new facts by fine-tuning?</b></summary>

Partly, and unreliably. Fine-tuning on documents teaches some facts, but recall is inconsistent, the model can't cite a source, facts can't be updated or deleted without re-training, and new facts can increase hallucination on related questions. Studies comparing the two found RAG consistently better for knowledge, including facts present during pre-training. Use fine-tuning to teach how to use retrieved context (format, citations, refusing when the context lacks the answer) and RAG to supply the facts.

</details>

<details>
<summary><b>Q3. What does fine-tuning a small model buy you, and what does it cost?</b></summary>

Gains: lower cost per request and lower latency on a narrow task, often matching a large model on that task; shorter prompts, because examples move into the weights; and a model you can self-host. Costs: collecting and maintaining data, training runs, evals, serving infrastructure, re-training when you change the task or upgrade the base model, and worse performance outside the task. The usual path is to prove the task with a large model and prompts, collect its outputs (checked for quality) as training data, and distill into a small model once volume justifies it.

</details>

<details>
<summary><b>Q4. How many examples do you need?</b></summary>

It depends on the task. For format and style, a few hundred good examples are often enough (LIMA used 1,000 for broad instruction following). Harder tasks and new skills need thousands to hundreds of thousands. Quality and diversity matter more than count: a few hundred varied, correct examples beat thousands of near duplicates. Measure instead of guessing: train on 25%, 50% and 100% of the data and look at the eval curve; if it is still rising, more data will help.

</details>

### LoRA and QLoRA

<details>
<summary><b>Q5. Explain LoRA.</b></summary>

LoRA freezes each targeted weight matrix W and learns an update ΔW = (α/r) B A, where A is r × d_in and B is d_out × r with a small rank r. B starts at zero, so training starts from the base model. Only A and B are trained: in [9.10.2](#9102-full-fine-tuning-lora-and-qlora), LoRA on opt-125m's query and value matrices trained 0.24% of the parameters. It saves optimizer memory (no Adam states for frozen weights), produces small adapter files (84 MB for Llama 3.1 8B at r = 16), allows many adapters on one base model, and can be merged into W for serving without extra latency.

</details>

<details>
<summary><b>Q6. How do you choose LoRA's rank, alpha, target layers and learning rate?</b></summary>

Start with all linear layers (attention and MLP), rank 16, alpha 16 or 32, and a learning rate around 10 times what full fine-tuning would use (about 1e-4 to 2e-4 for 7–8B models). Raise the rank for harder tasks or larger datasets if the training loss plateaus above full fine-tuning's. Attention-only LoRA was found to underperform even at matched parameter counts. Tune the learning rate first, since alpha and learning rate interact, and use 1–3 epochs. Pick by held-out eval, not training loss.

</details>

<details>
<summary><b>Q7. LoRA or full fine-tuning?</b></summary>

LoRA by default: much less memory, cheaper experiments, small adapters, multi-adapter serving, and less forgetting. Research found LoRA matches full fine-tuning on small and medium instruction datasets but falls behind on very large training sets (continued pre-training, large code or math corpora) where it runs out of capacity. In [9.10.2](#9102-full-fine-tuning-lora-and-qlora), on 361 examples, LoRA reached 99% exact match on held-out phrasings and full fine-tuning 82%, and full fine-tuning raised perplexity on unrelated text from 46 to 88, against 66 for LoRA on q and v. That is one small experiment with one seed, but it shows the forgetting trade-off.

</details>

<details>
<summary><b>Q8. What does QLoRA add on top of LoRA?</b></summary>

It stores the frozen base model in 4-bit NF4 (about 0.5 bytes per parameter instead of 2), trains 16-bit LoRA adapters on top, and adds double quantization of the scales and paged optimizers for memory spikes. Memory for an 8B model drops from about 17 GB (LoRA) to about 5 GB before activations, and a 70B model fits on one 48 GB GPU. The cost is slower training (dequantizing weights on every pass) and some quality loss from the quantized base: in 9.10.2, the QLoRA-style run matched LoRA on the unquantized model at 99% exact match, with slightly more forgetting (perplexity 91 against 89). An earlier version also rounded the embedding matrix, which QLoRA keeps in 16-bit, and dropped to 85%.

</details>

<details>
<summary><b>Q9. What is NF4, and why not evenly spaced 4-bit levels?</b></summary>

Pre-trained weights are roughly normally distributed, so most values are near zero. NF4 places its 16 levels at quantiles of a normal distribution (with an exact zero), so each level covers about the same share of weights. In [9.10.2](#9102-full-fine-tuning-lora-and-qlora), on normally distributed values NF4's rounding error was 0.0085 against 0.0116 for evenly spaced levels, and rounding opt-125m's weights gave perplexity 49.9 against 52.0 (unquantized 46.1). Both use a scale per block of 64 weights.

</details>

<details>
<summary><b>Q10. How much GPU memory does it take to fine-tune an 8B model?</b></summary>

Full fine-tuning with Adam in mixed precision needs about 16 bytes per parameter (BF16 weights and gradients, FP32 master weights, two FP32 Adam moments): 128 GB for 8B, so several GPUs with sharding (FSDP or DeepSpeed ZeRO). LoRA needs the frozen BF16 weights (16 GB) plus 16 bytes per adapter parameter: about 17 GB. QLoRA needs about 0.5 bytes per base parameter plus adapters: about 5 GB. Add activations, which grow with batch size and sequence length; gradient checkpointing reduces them at the cost of recomputation ([9.10.4](#9104-fine-tuning-memory)).

</details>

### Data

<details>
<summary><b>Q11. How do you prepare data for supervised fine-tuning?</b></summary>

Write the eval set first, from production-like inputs. Collect examples from logs, experts or corrected model outputs; format them with the model's chat template and the production system prompt; compute the loss only on assistant tokens; remove duplicates, near duplicates, wrong labels and unsafe content; balance classes; check that no eval example (or near copy) is in training; and keep a data card noting sources, filters and licences. Review a random sample by hand: bugs in data look like model problems later.

</details>

<details>
<summary><b>Q12. Why mask the prompt tokens in the loss?</b></summary>

The goal is to learn the response given the prompt. With loss on prompt tokens the model also learns to generate prompts, which wastes capacity, can make it continue with user-style text, and lets long prompts dominate the loss so the response signal is weak. In [9.10.2](#9102-full-fine-tuning-lora-and-qlora) the labels are -100 (ignored) for prompt positions and the token ids only for the answer and end-of-sequence token. Training on the end-of-sequence token also teaches the model when to stop.

</details>

<details>
<summary><b>Q13. How do you generate synthetic training data, and what can go wrong?</b></summary>

Options: templates with variation, a strong model writing examples from seed tasks (Self-Instruct), a strong model answering real prompts (distillation), or a model rewriting real examples. Problems: low diversity (many near duplicates), wrong labels, the generator's style leaking in, generator bugs (in [9.10.1](#9101-synthetic-data-with-quality-checks), `str.capitalize()` lowercased order ids so labels didn't match text), label imbalance (deduplication left the "other" class at 42 examples against 80 for the others), model collapse when training repeatedly on generated data, and provider terms that restrict training on outputs. Verify automatically where possible, deduplicate by embedding similarity, mix in real data, and review a sample.

</details>

<details>
<summary><b>Q14. How do you detect overlap between training and eval data?</b></summary>

Exact matching after normalization (lowercase, whitespace, numbers replaced), n-gram overlap, and embedding similarity for paraphrases. In [9.10.1](#9101-synthetic-data-with-quality-checks), with ids masked, 2% of eval messages had a near-identical training message; copying 20 training examples into the eval set raised that to 18%. Split by source, user, time or template rather than randomly when examples are correlated, so the eval measures generalization.

</details>

<details>
<summary><b>Q15. What is distillation, and when would you use it?</b></summary>

Training a smaller student model to reproduce a larger teacher's behaviour, either on the teacher's generated outputs (sequence-level distillation, the usual approach with API models) or on its token probabilities (logit distillation, which needs access to them). Use it when a large model does a task well but costs too much or is too slow at your volume. Check the teacher's outputs for quality before training, evaluate the student against the teacher on held-out data, and check the teacher provider's terms.

</details>

### Preference tuning

<details>
<summary><b>Q16. Explain RLHF.</b></summary>

Three stages: supervised fine-tuning on demonstrations; a reward model trained on human comparisons of model outputs (which of two is better); and reinforcement learning (PPO) to maximize the reward model's score, with a KL penalty against the SFT model so the policy doesn't drift into outputs that fool the reward model. InstructGPT showed a 1.3B RLHF model preferred by labelers over 175B GPT-3. Drawbacks: four models in memory, unstable training, and reward hacking.

</details>

<details>
<summary><b>Q17. How does DPO work, and why is it popular?</b></summary>

DPO turns the RLHF objective into a loss on preference pairs: increase the policy's log-probability ratio (against a frozen reference) for the chosen response relative to the rejected one, passed through a log-sigmoid and scaled by β. There is no reward model, no sampling during training and no RL loop: it trains like supervised learning, needing only the policy and reference. Popular because it is simpler and more stable than PPO-based RLHF. It still needs good preference data, an SFT starting point, and evals, since it can drift and can learn spurious preferences such as length.

</details>

<details>
<summary><b>Q18. What does β control in DPO?</b></summary>

How strongly the policy is held to the reference model. A small β lets the policy move far to satisfy the preferences; a large β keeps it close. In [9.10.3](#9103-dpo-after-sft), both β = 0.1 and β = 0.5 removed unhelpful replies, but β = 0.1 pushed the rejected replies' log-probability down by 93 against 24 and raised perplexity on unrelated text to 276 against 156. Choose β (and the learning rate) by held-out evals that include general ability, not only the preference accuracy.

</details>

<details>
<summary><b>Q19. If you have preference pairs, why not just fine-tune on the chosen responses?</b></summary>

Often you should try that first: it is simple and strong. In [9.10.3](#9103-dpo-after-sft), SFT on the chosen replies only removed unhelpful replies as well as DPO did, with less drift (perplexity 91 against 156–276). DPO adds value when the rejected responses carry information SFT can't use: near-miss answers that differ in a subtle way, or when you can't filter to only-good examples but can compare pairs. Many pipelines do both: SFT on good examples, then DPO on pairs collected from the SFT model's own outputs.

</details>

<details>
<summary><b>Q20. What are KTO, ORPO and GRPO?</b></summary>

KTO trains on unpaired examples labelled good or bad, which matches thumbs-up and thumbs-down product data. ORPO adds an odds-ratio penalty for rejected responses to the SFT loss, so one stage does both and no reference model is needed. GRPO is an RL method: sample several answers per prompt, score them (often with a verifiable checker such as unit tests or exact answers), and update toward answers that beat the group average, without the separate value model PPO uses. GRPO is used for reasoning models on math and code; KTO and ORPO are alternatives to DPO for preference data.

</details>

### Evaluation and operations

<details>
<summary><b>Q21. How do you evaluate a fine-tuned model?</b></summary>

Against the base model and the best prompted alternative on: the task eval with held-out inputs that differ from training (new phrasings, sources or time periods); general ability on unrelated tasks to catch forgetting; safety and refusal behaviour; format validity; and side-by-side judgments on real prompts. In [9.10.2](#9102-full-fine-tuning-lora-and-qlora), the few-shot prompt produced valid JSON every time but got 0% exact, which a format-only check would have missed. Check results per category (each intent) too.

</details>

<details>
<summary><b>Q22. What is catastrophic forgetting, and how do you limit it?</b></summary>

Losing abilities the model had before fine-tuning, because training on a narrow task moves weights other tasks rely on. Limit it with LoRA (fewer and smaller weight changes), a lower learning rate and fewer epochs, mixing some general instruction data into training, and DPO with a larger β. Measure it with general evals before and after. In 9.10.2, perplexity on unrelated text rose from 46 to 66 with LoRA on q and v and to 88 with full fine-tuning.

</details>

<details>
<summary><b>Q23. Can fine-tuning hurt a model's safety behaviour?</b></summary>

Yes. Fine-tuning can weaken refusals and safety training, even with benign data, because it shifts the model's behaviour broadly, and a small number of harmful examples can do much more. Include refusal and safety cases in the eval, keep some safety data in the training mix, screen training data, and run red-team tests ([topic 7](07-ai-security.md#79-red-teaming-monitoring-and-audit)) before releasing a fine-tuned model.

</details>

<details>
<summary><b>Q24. How do you serve many fine-tuned variants efficiently?</b></summary>

Train them as LoRA adapters on one base model and serve with multi-LoRA support (vLLM, or providers that host adapters): the base model loads once, adapters (megabytes each) are loaded on demand, and each request names its adapter, so many customers or tasks share GPUs. Merge an adapter into the base only when one variant serves most traffic and you want to avoid any adapter overhead. Version adapters with their base model, since an adapter only works with the base it was trained on.

</details>

<details>
<summary><b>Q25. The base model you fine-tuned gets a new version. What do you do?</b></summary>

Re-run evals on the new base with prompting alone, since it may now meet the bar without fine-tuning. If not, re-train the adapter on the same data and config (adapters don't transfer between base versions), compare with the old fine-tuned model on the full eval set, and release through shadow traffic and a canary. Keep the data, config and eval pipeline versioned so re-training is routine rather than a project.

</details>

### Distillation disputes

<details>
<summary><b>Q26. Where is the line between legitimate and illicit distillation?</b></summary>

The technique is the same; what differs is whether you have the right to use the teacher's outputs. Legitimate: distilling your own models; distilling an open-weight model whose licence allows it; using API outputs where the provider's terms allow training on them. Illicit: training on a provider's outputs against its terms, especially through fake accounts or resellers set up to get around access restrictions. The 2026 dispute adds a policy argument. US labs say illicit distillation lets competitors catch up without the chips that export controls restrict, and strips out safety training. China and some industry voices answer that all models learn from other people's content, and that distillation can close a gap but can't produce a better model than the teacher. In an interview, give both sides, then say what you would do in practice: check the licence or terms before using any model's outputs as training data, and record where each training set came from ([9.5](#distillation-in-the-news-the-2026-dispute)).

</details>

<details>
<summary><b>Q27. You run an LLM API. How would you detect accounts collecting outputs for distillation?</b></summary>

Treat it as anomaly detection with few labels. Per account, compute behaviour features: requests per day; template repetition (normalize prompts to a skeleton or MinHash signature and measure how much the top few templates cover); the share of prompts asking for step-by-step reasoning or rubric grading; and topic entropy (a narrow focus is suspicious). Score each feature against the population with a robust z-score (median and MAD), because the outliers you are looking for would distort a mean and standard deviation. Volume and repetition alone flag legitimate automation such as a customer's CI pipeline, so require the most specific signal (training-data requests) plus others. Then use coordination: build a graph of accounts linked by shared payment methods, IP ranges, device fingerprints or matching timing, and expand from high-confidence accounts to their component. That finds accounts that stay quiet on every behaviour signal. Weight the edges, because one reseller's payment method can be shared by many legitimate customers. Send flags to human review before banning, track precision on reviewed cases, and expect the campaign to adapt (paraphrased prompts, spread-out load), so retrain the features on new confirmed cases. [9.10.7](#9107-flagging-accounts-that-look-like-a-distillation-campaign) shows the effect: volume alone caught 3 of 40 campaign accounts; requiring reasoning requests plus two other signals, then expanding through shared payment methods, caught all 40 with no false positives.

</details>

## 9.10 Code

All scripts are in [`code/09_finetuning/`](code/09_finetuning/) and were run on 13 Dec 2026 on an Apple M3 laptop (CPU) with 8 GB of memory; output is shown under each. 9.10.6 uses libraries that need a GPU for real models and was not run. 9.10.7 uses only the Python standard library and was run on 16 Dec 2026.

### 9.10.1 Synthetic data with quality checks

File: [`data.py`](code/09_finetuning/data.py)

```python
def make_example(intent: str, template: str, rng: random.Random) -> dict:
    oid = f"{rng.choice('ABCDEFGH')}{rng.randint(1000, 9999)}" if "{id}" in template else None
    text = rng.choice(PREFIXES) + template.format(id=oid)
    if rng.random() < 0.3:
        text = text[0].upper() + text[1:]           # not str.capitalize(), which lowercases the order id
    return {"text": text, "target": json.dumps({"intent": intent, "order_id": oid})}


def generate(split: str, per_intent: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    return [make_example(intent, rng.choice(t[split]), rng)
            for intent, t in TEMPLATES.items() for _ in range(per_intent)]


def dedupe(rows: list[dict], threshold: float = 0.97):
    """Drop exact duplicates, then near-duplicates by embedding cosine similarity."""
    import numpy as np
    from sentence_transformers import SentenceTransformer
    seen, exact = set(), []
    for r in rows:
        if r["text"].lower() not in seen:
            seen.add(r["text"].lower())
            exact.append(r)
    vecs = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2").encode(
        [r["text"] for r in exact], normalize_embeddings=True)
    keep = []
    for i in range(len(exact)):
        if not keep or float(np.max(vecs[keep] @ vecs[i])) < threshold:
            keep.append(i)
    return [exact[i] for i in keep], len(rows) - len(exact), len(exact) - len(keep)


def contamination(train: list[dict], evals: list[dict], threshold: float = 0.9) -> float:
    """Share of eval examples with a near-identical training example (template text, ignoring the id)."""
    import numpy as np
    from sentence_transformers import SentenceTransformer
    strip = lambda t: "".join("#" if c.isdigit() else c for c in t.lower())
    m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    a = m.encode([strip(r["text"]) for r in train], normalize_embeddings=True)
    b = m.encode([strip(r["text"]) for r in evals], normalize_embeddings=True)
    return float(((b @ a.T).max(axis=1) >= threshold).mean())
```

```text
Generated 400 training messages; removed 36 exact and 3 near-duplicates -> 361
Label balance (train): {'track': 79, 'refund': 80, 'cancel': 80, 'change_address': 80, 'other': 42}
Eval set: 100 messages from templates not used in training
Eval examples nearly identical to a training example: 2%
Same check after copying 20 training examples into the eval set: 18%
  'hello! has G1663 shipped yet'                   -> {"intent": "track", "order_id": "G1663"}
  'urgent: has G5969 shipped yet'                  -> {"intent": "track", "order_id": "G5969"}
  "hi, hey, where's my parcel for C5617??"         -> {"intent": "track", "order_id": "C5617"}
  'status of package B5179?'                       -> {"intent": "track", "order_id": "B5179"}
  "Hi, my order H7219 still hasn't come, where is it" -> {"intent": "track", "order_id": "H7219"}
```

Training and evaluation use different templates, so the eval tests whether the model learned the task. Deduplication removed 36 exact and 3 near duplicates and left the "other" class with half as many examples as the rest, because it has fewer distinct phrasings. The contamination check finds 2% overlap in the clean split and 18% once 20 training examples are copied into the eval set. An earlier version used `str.capitalize()`, which lowercased the order id in some messages while the label kept it uppercase; `test_order_id_in_label_appears_verbatim_in_text` now catches that.

### 9.10.2 Full fine-tuning, LoRA and QLoRA

File: [`finetune.py`](code/09_finetuning/finetune.py). LoRA and NF4:

```python
class LoRALinear(nn.Module):
    """y = W x + (alpha / r) * B A x, with W frozen. B starts at zero, so training starts from the base model."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: int = 16):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.A = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale

    def merged(self) -> nn.Linear:
        """Fold the adapter into the base weight, so serving has no extra cost."""
        out = copy.deepcopy(self.base)
        out.weight.data += self.scale * (self.B @ self.A).to(out.weight.dtype)
        return out


def merge_lora(model):
    """Replace every LoRALinear with a plain Linear holding W + scale * B A."""
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                setattr(module, name, child.merged())
    return model


def apply_lora(model, targets: tuple[str, ...], r: int = 8, alpha: int = 16):
    for p in model.parameters():
        p.requires_grad_(False)
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and child_name in targets:
                setattr(module, child_name, LoRALinear(child, r, alpha))
    return model


# ---- NF4 (4-bit NormalFloat, from the QLoRA paper) ---------------------------------------------------------
def nf4_levels() -> torch.Tensor:
    """16 levels at quantiles of a standard normal, with an exact zero, scaled to [-1, 1] (as in bitsandbytes)."""
    offset = 0.9677083
    pos = norm.ppf(torch.linspace(offset, 0.5, 9)[:-1].numpy()).tolist()
    neg = (-norm.ppf(torch.linspace(offset, 0.5, 8)[:-1].numpy())).tolist()
    levels = torch.tensor(sorted(pos + [0.0] + neg))
    return levels / levels.abs().max()


def quantize_4bit(w: torch.Tensor, levels: torch.Tensor, group: int = 64) -> torch.Tensor:
    """Round each group of `group` weights to the nearest level times the group's absolute maximum."""
    g = w.reshape(-1, group)
    scale = g.abs().amax(dim=1, keepdim=True)
    mid = (levels[1:] + levels[:-1]) / 2                       # boundaries halfway between levels
    idx = torch.bucketize((g / scale).contiguous(), mid)       # nearest level, without a 16x temporary tensor
    return (levels[idx] * scale).reshape(w.shape)
```

Training with the loss on the answer tokens only:

```python
def batches(rows, size, rng):
    order = torch.randperm(len(rows), generator=rng).tolist()
    for i in range(0, len(order), size):
        chunk = [rows[j] for j in order[i:i + size]]
        p_ids = [tok(prompt(r["text"])).input_ids for r in chunk]
        t_ids = [tok(" " + r["target"], add_special_tokens=False).input_ids + [tok.eos_token_id] for r in chunk]
        width = max(len(p) + len(t) for p, t in zip(p_ids, t_ids))
        ids = torch.full((len(chunk), width), tok.pad_token_id)
        labels = torch.full((len(chunk), width), -100)                     # -100 = ignored by the loss
        mask = torch.zeros((len(chunk), width), dtype=torch.long)
        for k, (p, t) in enumerate(zip(p_ids, t_ids)):
            seq = p + t
            ids[k, :len(seq)] = torch.tensor(seq)
            labels[k, len(p):len(seq)] = torch.tensor(t)                    # loss only on the answer tokens
            mask[k, :len(seq)] = 1
        yield ids.to(DEVICE), mask.to(DEVICE), labels.to(DEVICE)


def train(model, rows, lr: float, epochs: int = 4, batch: int = 16) -> float:
    model.to(DEVICE).train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, foreach=False)
    rng = torch.Generator().manual_seed(0)
    start = time.perf_counter()
    for _ in range(epochs):
        for ids, mask, labels in batches(rows, batch, rng):
            loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
    del opt
    return time.perf_counter() - start
```

```text
facebook/opt-125m on cpu; 361 training and 100 held-out examples, 4 epochs

NF4 levels: -1.0000, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0.0000, 0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0000
  evenly spaced INT4  error on normal weights 0.01161; opt-125m perplexity after rounding 51.96
  NF4                 error on normal weights 0.00849; opt-125m perplexity after rounding 49.87
  unquantized         opt-125m perplexity 46.05

Method                            trainable   share   time valid JSON  exact  intent order id  perplexity
few-shot prompt, no training         0.00M   0.00%     0s       100%     0%     20%      20%       46.05
full fine-tuning                   125.24M 100.00%    86s       100%    82%     82%      82%       88.29
LoRA r=8 on q, v                     0.29M   0.24%    37s       100%    99%     99%     100%       65.81
LoRA r=8 on all linear layers        1.33M   1.06%    42s       100%    99%     99%     100%       88.63
QLoRA-style: NF4 base + LoRA         1.33M   1.06%    51s       100%    99%     99%      99%       91.05
```

- **Few-shot prompting:** opt-125m produced valid JSON every time but never the right answer: it returned `cancel` with no order id for every message.
- **LoRA on q and v:** 99% exact match on phrasings it never saw, training 0.29M of 125M parameters in 37 s, with the least forgetting (perplexity on unrelated text 66 against 46 before).
- **Full fine-tuning:** 82% exact match and perplexity 88. With 361 examples and every weight free to move, it fit the training phrasings more and generalized less.
- **LoRA on all linear layers:** the same accuracy as q and v, with more forgetting. This task is easy enough that more adapter capacity didn't help; on harder tasks, LoRA on all layers does better.
- **QLoRA-style (NF4 base, output layer and embedding kept in full precision as in QLoRA):** 99%, the same as LoRA on the unquantized model. An earlier version also rounded the shared embedding matrix and reached only 85%; a test now checks that it stays unquantized.

These results come from one run with one seed on a small task; repeat with several seeds before drawing firm conclusions.

### 9.10.3 DPO after SFT

File: [`dpo.py`](code/09_finetuning/dpo.py)

```python
def dpo(policy, ref, data, beta, epochs=3, batch=8, lr=1e-4):
    params = [p for p in policy.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    rng = random.Random(0)
    for _ in range(epochs):
        rng.shuffle(data)
        for i in range(0, len(data), batch):
            chunk = data[i:i + batch]
            prompts, chosen, rejected = [c[0] for c in chunk], [c[1] for c in chunk], [c[2] for c in chunk]
            pc, pr = seq_logprob(policy, prompts, chosen), seq_logprob(policy, prompts, rejected)
            with torch.no_grad():
                rc, rr = seq_logprob(ref, prompts, chosen), seq_logprob(ref, prompts, rejected)
            loss = -F.logsigmoid(beta * ((pc - rc) - (pr - rr))).mean()
            loss.backward()
            opt.step()
            opt.zero_grad()
```

```text
240 training pairs, 60 held-out prompts with new phrasings; LoRA r=8, 3 samples per prompt at temperature 1
Log-probability changes and reward accuracy are relative to the SFT-on-history model.

Model                          unhelpful  states id  reward acc   chosen rejected perplex.   first sample
base model                            0%        21%          0%    -53.7    -16.6     46.0   'C2033 will arrive in the mail within the nex'
SFT on history (reference)           43%        56%          0%      0.0      0.0     94.0   'Contact support.'
SFT on chosen replies only            0%        99%        100%      0.5    -33.1     91.0   'Order C2033 is on its way and should arrive '
SFT + DPO, beta 0.1                   0%        94%        100%     -3.1    -93.2    276.4   'order C2033 is on its way and should arrive '
SFT + DPO, beta 0.5                   0%        92%        100%     -0.1    -23.7    155.7   'Order C2033 is on its way and should arrive '
```

- **SFT on historical replies:** the model copies the data, so 43% of its replies are unhelpful.
- **SFT on chosen replies, and SFT followed by DPO:** both remove unhelpful replies and state the order id in over 90% of samples.
- **How DPO gets there:** mostly by lowering the probability of rejected replies (−93 at β = 0.1, −24 at β = 0.5). The chosen replies' probability barely moves.
- **Drift:** DPO moves the model further from general text than SFT on chosen replies does (perplexity 276 and 156, against 91), and more at smaller β.

On this data, filtering to good replies and running SFT was as effective as DPO, with less drift. DPO earns its place when the pairs differ in ways that filtering can't capture.

### 9.10.4 Fine-tuning memory

File: [`memory.py`](code/09_finetuning/memory.py)

```python
# bytes per parameter
FULL = 2 + 2 + 4 + 4 + 4      # BF16 weights + BF16 gradients + FP32 master weights + Adam first and second moments
FROZEN_BF16 = 2
FROZEN_NF4 = 0.5 + 0.127 / 8  # 4-bit weights + quantization constants with double quantization (QLoRA paper)
ADAPTER = FULL                # adapters are trained like a full model, but there are few of them


def plan(m: Arch, r: int = 16) -> dict:
    p = m.params_b * 1e9
    a = m.lora_params(r)
    return {"full fine-tuning": p * FULL / GB,
            f"LoRA r={r}": (p * FROZEN_BF16 + a * ADAPTER) / GB,
            f"QLoRA r={r}": (p * FROZEN_NF4 + a * ADAPTER) / GB,
            "adapter params": a}
```

```text
Memory for weights, gradients and optimizer states (activations not included)

Llama-3.1-8B: LoRA adapters r=16 on all linear layers = 42M parameters (0.52% of the model), adapter file 84 MB in BF16
  full fine-tuning     128.5 GB   needs 1.9+ 80 GB GPUs
  LoRA r=16             16.7 GB   fits on one 24 GB GPU
  QLoRA r=16             4.8 GB   fits on one 24 GB GPU

Llama-3.1-70B: LoRA adapters r=16 on all linear layers = 207M parameters (0.29% of the model), adapter file 414 MB in BF16
  full fine-tuning    1129.6 GB   needs 16.6+ 80 GB GPUs
  LoRA r=16            144.5 GB   needs 2.1+ 80 GB GPUs
  QLoRA r=16            39.7 GB   fits on one 48 GB GPU
```

### 9.10.5 Tests

File: [`test_finetune.py`](code/09_finetuning/test_finetune.py)

```python
def test_lora_starts_as_the_base_layer_and_merges_exactly():
    torch.manual_seed(0)
    base = nn.Linear(32, 16)
    lora = LoRALinear(base, r=4, alpha=8)
    x = torch.randn(5, 32)
    assert torch.allclose(lora(x), base(x))                       # B = 0 at the start
    lora.B.data.normal_()
    assert torch.allclose(lora(x), lora.merged()(x), atol=1e-5)  # folding B A into W gives the same output
def test_dpo_loss_is_log2_when_policy_equals_reference():
    pc = pr = rc = rr = torch.tensor([-12.0, -30.0])
    loss = -F.logsigmoid(0.1 * ((pc - rc) - (pr - rr))).mean()
    assert loss.item() == pytest.approx(math.log(2))
```

```text
$ pytest -q test_finetune.py
9 passed in 6.07s
```

The tests check that a LoRA layer starts equal to its base layer and merges exactly; that only adapter weights train and merging removes them; that the NF4 levels match the bitsandbytes table; that NF4 rounds normal weights better than even levels; that every labelled order id appears in its message; that eval templates differ from training templates; the memory rules; and that the DPO loss equals log 2 when the policy equals the reference.

### 9.10.6 The same with PEFT and TRL

Not run. With the [PEFT](https://huggingface.co/docs/peft/index) and [TRL](https://huggingface.co/docs/trl/index) libraries the experiments above become a few lines, following the [SFT](https://huggingface.co/docs/trl/sft_trainer) and [DPO](https://huggingface.co/docs/trl/dpo_trainer) trainer docs:

```python
from datasets import Dataset
from peft import LoraConfig
from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer

lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")

# SFT: conversational format; the trainer applies the chat template and can train on assistant turns only
sft_data = Dataset.from_list([{"messages": [{"role": "user", "content": "where is my order A1234"},
                                            {"role": "assistant", "content": '{"intent": "track", "order_id": "A1234"}'}]}])
sft = SFTTrainer(model="Qwen/Qwen2.5-1.5B-Instruct", train_dataset=sft_data, peft_config=lora,
                 args=SFTConfig(output_dir="sft-out", num_train_epochs=2, learning_rate=2e-4,
                                assistant_only_loss=True))
sft.train()

# DPO: preference format with an explicit prompt
pref_data = Dataset.from_list([{"prompt": [{"role": "user", "content": "where is my order A1234?"}],
                                "chosen": [{"role": "assistant", "content": "Order A1234 arrives Friday."}],
                                "rejected": [{"role": "assistant", "content": "Please check the website."}]}])
dpo = DPOTrainer(model="sft-out", train_dataset=pref_data, peft_config=lora,
                 args=DPOConfig(output_dir="dpo-out", beta=0.1, learning_rate=5e-6))
dpo.train()
```

### 9.10.7 Flagging accounts that look like a distillation campaign

File: [`distillation_detect.py`](code/09_finetuning/distillation_detect.py). Tests: [`test_distillation_detect.py`](code/09_finetuning/test_distillation_detect.py).

The script simulates a week of API logs: 300 ordinary accounts; 3 legitimate automation accounts (a customer's CI pipeline generating unit tests all day); and a campaign of 40 accounts sharing 5 payment methods. The campaign has 30 collectors (high volume, a few templates, 60% of prompts ask for step-by-step reasoning) and 10 graders (ordinary volume, one rubric-grading template, no reasoning requests). It then compares three detectors.

```python
def skeleton(prompt):
    """The prompt with numbers removed, cut to its first 6 words: a template key."""
    return " ".join(re.sub(r"\d+", "#", prompt).lower().split()[:6])

def features(logs):
    by_acct = defaultdict(list)
    for acct, day, minute, prompt in logs:
        by_acct[acct].append(prompt)
    out = {}
    for acct, prompts in by_acct.items():
        skel = Counter(skeleton(p) for p in prompts)
        top3 = sum(c for _, c in skel.most_common(3))
        out[acct] = {
            "per_day": len(prompts) / DAYS,
            "template_share": top3 / len(prompts),          # how much the top 3 templates cover
            "cot_share": sum(bool(COT_RE.search(p)) for p in prompts) / len(prompts),
            "topic_entropy": entropy(Counter(topic_of(p) for p in prompts)),
        }
    return out

def robust_z(values):
    """(x - median) / (1.4826 * MAD): a z-score that a few outliers can't distort."""
    med = median(values)
    mad = median(abs(v - med) for v in values) or 1e-9
    return [(v - med) / (1.4826 * mad) for v in values]

def detect(feats, payment):
    hits = outlier_signals(feats)        # per account: the signals with robust z > 3.5
    any3 = {a for a, h in hits.items() if len(h) >= 3}
    cot_plus2 = {a for a, h in hits.items() if "cot_share" in h and len(h) >= 3}
    cards = defaultdict(set)
    for a, card in payment.items():
        cards[card].add(a)
    expanded = set(cot_plus2)
    for a in cot_plus2:
        expanded |= cards[payment[a]]    # every account sharing a payment method
    return any3, expanded
```

```text
179,799 requests from 343 accounts; 40 belong to the campaign

signal (median)     others  campaign
per_day              21.00    396.00
template_share        0.17      1.00
cot_share             0.03      0.60
topic_entropy         2.78      1.00

detector                             caught  false +  precision  recall
volume above 99th percentile              3        0       1.00    0.07
any 3 of 4 signals                       30        3       0.91    0.75
reasoning + 2 others, then payment       40        0       1.00    1.00

false positives of 'any 3 of 4': ['ci-bot0', 'ci-bot1', 'ci-bot2']
graders missed by 'any 3 of 4':   10
```

What the output shows:
- **Volume alone fails:** the campaign spreads its load, and legitimate heavy users are as busy as most of its accounts, so a volume cut catches 3 of 40.
- **Generic outlier rules flag automation:** the CI pipeline is high-volume, templated and narrow, so it scores on 3 of 4 signals, exactly like a collector. What it never does is ask for reasoning traces, which is why the third detector requires that signal.
- **Coordination finds the quiet accounts:** the 10 graders are outliers on only template repetition and topic focus, so no behaviour rule should flag them on its own. They share payment methods with collectors, and the expansion step picks up all 10.

The data is simulated and the campaign is easier to separate than a real one, so treat the numbers as an illustration of why each layer is needed, not as expected performance. In production a shared payment method can belong to a reseller with many legitimate customers, so weight the links and send flags to review ([Q27](#distillation-disputes)).

```text
$ pytest -q test_distillation_detect.py
4 passed in 1.29s
```

The tests check that the robust z-score ignores a few outliers, that slot variants of a prompt map to one template, that the CI pipeline is never an outlier on reasoning requests, and that the payment expansion finds all 10 graders with no false positives.

## 9.11 Build project

**Fine-tune a small open model for one task and decide whether it beats prompting.**

1. Pick a narrow task from an earlier project (extraction, classification, routing from [topic 6](06-ai-system-design.md#6104-evaluating-routing-policies), or a fixed answer format).
2. Build an eval set of 200 production-like examples with phrasings and sources not used in training.
3. Create 1,000 training examples: real where possible, plus synthetic ones written by a strong model and checked automatically. Deduplicate and run the contamination check from [9.10.1](#9101-synthetic-data-with-quality-checks).
4. Measure the baselines: a strong API model with a prompt, and the small model with a few-shot prompt.
5. Fine-tune a 1–3B instruct model with LoRA (QLoRA on a 24 GB GPU or free notebook GPU) using PEFT and TRL; sweep the learning rate and rank; evaluate after each run, including a general-ability check.
6. Optionally collect pairs from the fine-tuned model's own outputs (one good, one bad per prompt) and run DPO.
7. Serve the adapter with vLLM ([topic 8](08-deployment.md#8128-serving-an-open-model-with-vllm)) and measure cost per 1,000 requests.

Done when: you have a table of accuracy, general-ability change, latency and cost per 1,000 requests for the API baseline, the few-shot small model and each fine-tuned variant, and a recommendation backed by it.

---

[← Back to contents](README.md) · Previous: [← 8. Deployment](08-deployment.md) · Next: [10. Backend →](10-backend.md)
