# 9. Fine-tuning

Fine-tuning changes a model's weights by training it on your examples. It is the right tool when prompting and retrieval can't get the behaviour you need: a fixed output format, a style, a narrow task done cheaply by a small model, or preferences that are easier to show than to describe. It is the wrong tool for teaching facts that change. This topic covers when to fine-tune, the methods (supervised fine-tuning, LoRA, QLoRA, preference tuning with RLHF and DPO, distillation), the data work that decides most of the outcome, how to evaluate and serve the result, and the RL environments that reinforcement learning on agent tasks trains in.

**[Study guide for this topic](study-guides/09-fine-tuning.md)** · [← Back to contents](README.md) · Previous: [← 8. Deployment](08-deployment.md) · Next: [10. Backend →](10-backend.md)

## Contents

- [9.1 Prompting, RAG or fine-tuning](#91-prompting-rag-or-fine-tuning)
- [9.2 The fine-tuning methods](#92-the-fine-tuning-methods)
- [9.3 Key concepts](#93-key-concepts)
- [9.4 LoRA and QLoRA](#94-lora-and-qlora)
- [9.5 Data, including synthetic data](#95-data-including-synthetic-data)
- [9.6 Preference tuning: RLHF, DPO and related methods](#96-preference-tuning-rlhf-dpo-and-related-methods)
- [9.7 Evaluating and serving a fine-tuned model](#97-evaluating-and-serving-a-fine-tuned-model)
- [9.8 AI that helps build AI](#98-ai-that-helps-build-ai)
  - [Models that write the training data](#models-that-write-the-training-data)
  - [Models that give the feedback](#models-that-give-the-feedback)
  - [Agents doing AI research](#agents-doing-ai-research)
- [9.9 RL environments](#99-rl-environments)
  - [What an environment contains](#what-an-environment-contains)
  - [Kinds of environment](#kinds-of-environment)
  - [Environments and evals](#environments-and-evals)
  - [Reward hacking](#reward-hacking)
  - [Task difficulty and GRPO](#task-difficulty-and-grpo)
  - [Who builds environments](#who-builds-environments)
- [9.10 Read and watch](#910-read-and-watch)
  - [Videos](#videos)
  - [MOOCs (full online courses)](#moocs-full-online-courses)
  - [Courses, repositories and interactive tools](#courses-repositories-and-interactive-tools)
  - [Practice questions online](#practice-questions-online)
- [9.11 Interview Q&A](#911-interview-qa)
  - [When to fine-tune](#when-to-fine-tune) (Q1–Q4)
  - [LoRA and QLoRA](#lora-and-qlora) (Q5–Q10)
  - [Data](#data) (Q11–Q15)
  - [Preference tuning](#preference-tuning) (Q16–Q20)
  - [Evaluation and operations](#evaluation-and-operations) (Q21–Q25)
  - [Distillation disputes](#distillation-disputes) (Q26–Q27)
  - [AI that helps build AI](#ai-that-helps-build-ai) (Q28–Q33)
  - [RL environments](#rl-environments) (Q34–Q40)
  - [Hosted options and debugging](#hosted-options-and-debugging) (Q41–Q42)
  - [Optimization theory](#optimization-theory) (Q43)
- [9.12 Code](#912-code)
- [9.13 Build project](#913-build-project)
- [Teaching notes](#teaching-notes)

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
| QLoRA | LoRA on a base model stored in 4-bit NF4 | 65B fine-tuning on one 48 GB GPU in the paper |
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
| RL environment | The tasks, tools, reward and sandbox a model practises in during RL | Soundness; difficulty that fits the model ([9.9](#99-rl-environments)) |
| Dynamic sampling | Dropping GRPO groups in which every answer got the same reward | Zero advantage; extra generation per batch |
| Hyperparameters | Learning rate, epochs, batch size, LoRA rank and alpha | LoRA's best learning rate is about 10× full fine-tuning's |
| Evaluation after fine-tuning | Task evals, general evals, safety evals, side-by-side with the base | Regression on things you didn't train for |
| Provider fine-tuning | Fine-tuning a hosted model through a provider's service | Available models, data terms, cost; what happens when the base retires (Q41) |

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
| Learning rate | About 10× the full fine-tuning rate (often 1e-4 to 2e-4 for 7B models) | The same post found the best LoRA learning rate about 10 times higher than full fine-tuning's (about 15 times for runs under about 100 steps) |
| Epochs | 1–3 | More epochs on small data overfit |
| Dropout | 0–0.1 | On the adapter input |

**QLoRA** ([Dettmers et al., 2023](https://arxiv.org/abs/2305.14314)) stores the frozen base model in 4-bit and trains LoRA adapters in 16-bit, back-propagating through the dequantized weights. Its three additions: the NF4 data type, whose 16 levels sit at quantiles of a normal distribution (pre-trained weights are roughly normal, so each level is used about equally often); double quantization, which quantizes the per-block scales themselves; and paged optimizers, which move optimizer states to CPU memory during memory spikes. The paper fine-tuned a 65B model on one 48 GB GPU while matching 16-bit fine-tuning on its benchmarks.

Memory for weights, gradients and optimizer states ([9.12.4](#9124-fine-tuning-memory)); activations come on top and depend on batch size and sequence length (gradient checkpointing trades compute for less activation memory):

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

**Synthetic data** fills gaps when real data is scarce: templates with variation ([9.12.1](#9121-synthetic-data-with-quality-checks)), a strong model writing examples from seed tasks ([Self-Instruct](https://arxiv.org/abs/2212.10560)), a strong model answering real prompts (distillation), or textbook-style generated data ([phi-1](https://arxiv.org/abs/2306.11644)). Risks and checks:
- **Diversity:** generated data repeats itself; vary seeds, personas, difficulty and phrasing, and deduplicate by embedding similarity.
- **Correctness:** verify with code (does the JSON parse, does the SQL run, do tests pass), a judge, or human review of a sample.
- **Bugs introduced by the generator:** in 9.12.1, `str.capitalize()` lowercased order ids in some messages while the labels kept them uppercase; a test now checks that every labelled id appears in its text.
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

Responses: classifiers and behavioural fingerprints on API traffic, stricter verification for the account types most abused (education, research and startup programmes), sharing indicators with other labs and cloud providers, and changing outputs for suspected distillers so they are less useful for training. [9.12.7](#9127-flagging-accounts-that-look-like-a-distillation-campaign) builds a small detector, and Q26–Q27 cover the interview questions.

## 9.6 Preference tuning: RLHF, DPO and related methods

**RLHF** ([InstructGPT](https://arxiv.org/abs/2203.02155)): SFT on demonstrations, then a reward model trained on human rankings of outputs, then reinforcement learning (PPO) to maximize that reward with a KL penalty that keeps the model close to the SFT model. Labelers preferred outputs of the 1.3B InstructGPT model to those of 175B GPT-3. RLHF needs four models in memory (policy, reference, reward, value) and careful tuning.

**DPO** ([Rafailov et al., 2023](https://arxiv.org/abs/2305.18290)) shows that the same objective can be optimized directly from preference pairs with a classification-style loss, without a reward model or sampling during training:

```math
\mathcal{L}_{\text{DPO}} = -\log \sigma\!\left(\beta \left[ \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right]\right)
```

where y_w is the preferred (chosen) response, y_l the rejected one, π_ref the frozen starting model (usually the SFT model), and β controls how far the policy may move from it. The term β log(π_θ / π_ref) acts as an implicit reward. In practice:
- DPO starts from an SFT model and uses it as the reference.
- It often lowers the probability of both responses, the rejected one more. In [9.12.3](#9123-dpo-after-sft), the chosen replies' log-probability barely moved while the rejected ones fell by 24 to 93.
- Smaller β allows more movement and more drift from the reference.
- Preference data can reward length: if chosen answers are usually longer, the model learns to be verbose.

Related methods: [KTO](https://arxiv.org/abs/2402.01306) learns from unpaired good and bad examples (thumbs up and down); [ORPO](https://arxiv.org/abs/2403.07691) combines SFT and preference tuning without a reference model; [GRPO](https://arxiv.org/abs/2402.03300) samples a group of answers per prompt, scores them with a reward (often a checker), and uses each answer's reward relative to the group average, which removes PPO's value model; it is used to train reasoning models on math and code.

## 9.7 Evaluating and serving a fine-tuned model

**Evaluate** against the base model and the best prompted alternative, on:
- the task eval with held-out phrasings and sources (9.12.2 used templates never seen in training);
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

## 9.8 AI that helps build AI

Labs now use models at each stage of building the next model: to write and filter training data, to supply the feedback signal in preference tuning and reinforcement learning, and, since 2025, to write the code and run the experiments of AI research. Taken far enough, a model that can design and train its successor is called recursive self-improvement. This section covers the methods you can use today, where they fail, and what the labs report about automating their own research.

### Models that write the training data

| Method | How it works | Source |
| --- | --- | --- |
| Self-Instruct, Evol-Instruct, Magpie | A strong model writes instructions and answers from a few seed tasks; Evol-Instruct rewrites them to be harder or broader; Magpie prompts an aligned model with an empty user turn so it writes its own user questions | [Self-Instruct](https://arxiv.org/abs/2212.10560), [WizardLM](https://arxiv.org/abs/2304.12244), [Magpie](https://arxiv.org/abs/2406.08464) |
| Rejection sampling | Generate several answers per prompt and keep the best one by a reward model, judge or checker; train on the kept answers | [Llama 3 paper](https://arxiv.org/abs/2407.21783) |
| Model-built data filters | Meta used Llama 2 to generate the training data for the text-quality classifiers that filter Llama 3's pretraining data | [Meta: Llama 3](https://ai.meta.com/blog/meta-llama-3/) |
| Reasoning traces from a stronger model | A reasoning model's step-by-step answers become supervised data for a smaller model; DeepSeek released small Qwen and Llama models trained this way on R1's outputs | [DeepSeek-R1](https://arxiv.org/abs/2501.12948) |

The checks in [9.5](#95-data-including-synthetic-data) apply to all of these: diversity, correctness, leaks into the eval set, and keeping real data in the mix.

### Models that give the feedback

- **Constitutional AI and RLAIF.** In [Constitutional AI](https://arxiv.org/abs/2212.08073), the model critiques and revises its own answers against a written list of principles, and is fine-tuned on the revisions. Then a model, not people, labels which of two answers better follows the principles; those AI preferences train the reward model for RL. This is RL from AI feedback (RLAIF). [Lee et al.](https://arxiv.org/abs/2309.00267) found RLAIF comparable to RLHF on summarization and on helpful and harmless dialogue, and better than a supervised fine-tuned baseline even when the labelling model was the same size as the policy.
- **Self-rewarding models.** In [Self-Rewarding Language Models](https://arxiv.org/abs/2401.10020), one model writes answers, judges them as an LLM judge, and trains on the resulting preference pairs with DPO ([9.6](#96-preference-tuning-rlhf-dpo-and-related-methods)), repeating the cycle. Three rounds on Llama 2 70B beat Claude 2, Gemini Pro and GPT-4 0613 on the AlpacaEval 2.0 leaderboard, and the model's judging improved along with its answers. AlpacaEval is itself scored by a GPT-4 judge, so part of that gain is measured by another model's preferences; the paper's small human evaluation also preferred each iteration's answers over the starting SFT model's.
- **Verifiable rewards.** Where an answer can be checked by code (a maths answer, unit tests, a proof checker), the check is the reward. [STaR](https://arxiv.org/abs/2203.14465) keeps the model's own reasoning only when it reaches the right answer and fine-tunes on it, repeatedly. [DeepSeek-R1](https://arxiv.org/abs/2501.12948) trained reasoning with reinforcement learning on checked answers, without human-written reasoning examples (GRPO, [9.6](#96-preference-tuning-rlhf-dpo-and-related-methods)).

Where these fail:
- **Judge errors become targets.** A policy optimized against an AI judge or reward model learns the judge's mistakes as well as its preferences: verbosity, flattery, a format the judge likes. [Gao et al.](https://arxiv.org/abs/2210.10760) measured this: as optimization against a proxy reward model increases, the true reward first rises and then falls. [9.12.9](#9129-optimizing-against-a-biased-judge) reproduces it with best-of-n against a judge that likes long answers.
- **Checkers can't be flattered; judges can.** In [9.12.8](#9128-a-model-that-improves-on-its-own-checked-solutions), a model trained on its own solutions that a checker accepted went from 4% to 42% correct on held-out targets. Trained on solutions a lenient judge accepted, it reached 21% correct while the judge approved 71%. A checker can still be gamed if it is narrow, for example code that special-cases the unit tests, so check samples by hand.
- **Models rate outputs from strong models too highly.** METR found that, compared with an expert scorer, model judges overestimated the quality of outputs from similarly strong or stronger models ([METR, Nov 2026](https://metr.org/blog/2026-11-20-q4-2026-capability-update/)).
- **Model collapse.** Training each generation only on the previous generation's output loses the rare cases first ([Shumailov et al., Nature 2024](https://www.nature.com/articles/s41586-024-07566-y)). Keeping the real data and adding synthetic data to it, instead of replacing it, avoids this ([Gerstgrasser et al.](https://arxiv.org/abs/2404.01413)). [9.12.10](#91210-model-collapse-over-10-generations) shows both.

### Agents doing AI research

| Date | What happened | Source |
| --- | --- | --- |
| Dec 2023 | FunSearch: an LLM proposes programs, an evaluator scores them, and the best are used to prompt the next proposals. It found new constructions for the cap set problem and bin-packing heuristics better than the standard ones | [Nature](https://www.nature.com/articles/s41586-023-06924-6) |
| Aug–Nov 2024 | The AI Scientist runs a research project end to end, from idea to written paper. MLE-bench (75 Kaggle competitions) and RE-Bench (7 ML research-engineering tasks, compared with human experts) start measuring agents on AI work | [AI Scientist](https://arxiv.org/abs/2408.06292), [MLE-bench](https://arxiv.org/abs/2410.07095), [RE-Bench](https://arxiv.org/abs/2411.15114) |
| Mar 2025 | METR finds the length of software tasks agents complete with 50% success has doubled about every 7 months for 6 years | [METR](https://arxiv.org/abs/2503.14499) |
| May 2025 | AlphaEvolve (Gemini proposing code changes, scored automatically) finds a data-centre scheduling heuristic that recovers 0.7% of Google's compute, speeds up a matrix-multiplication kernel in Gemini by 23% (1% less training time) and a FlashAttention kernel by up to 32.5%, and multiplies 4×4 complex matrices with 48 scalar multiplications | [Google DeepMind](https://deepmind.google/discover/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/) |
| Apr 2026 | Anthropic's automated researchers work on weak-to-strong supervision (can a weak model supervise a stronger one?). Two researchers tuning four existing methods for 7 days recovered at most 23% of the performance gap; 9 agents recovered 97% in 5 days (800 agent-hours, about $18,000). Humans chose the problem and the scoring, and Anthropic says the result didn't transfer cleanly to production-scale models | [Anthropic](https://alignment.anthropic.com/2026/automated-w2s-researcher/) |
| Jun 2026 | Anthropic reports that over 80% of code merged into its codebase in May 2026 was written by Claude; engineers merged 8× as much code per day in Q2 2026 as in 2024 (which it says overstates the productivity gain); on a fixed task of speeding up small-model training code, Claude went from about 3× (May 2025) to about 52× (Apr 2026), where a skilled researcher reaches 4× in 4–8 hours. It also reports large gaps in choosing goals and judging which direction to take | [Anthropic: When AI builds itself](https://www.anthropic.com/institute/recursive-self-improvement) |
| Sep 2026 | OpenAI says that by its own measurements it has an automated research intern (well-defined research tasks that take a skilled researcher a few days, under human direction); by mid-August its research organization used 3.1 agent-workdays for every human workday. Its next target is an automated AI researcher by March 2028 | [OpenAI](https://openai.com/index/research-acceleration-view-inside-openai/) |
| Nov 2026 | METR: on its combined task suites, time horizons now double about every 3.6 months; models usually match or beat skilled humans on its coding and optimization tasks, but show worse judgment than experts where feedback is slow or unclear. It says current evidence can't rule out drastic acceleration of AI research in the next couple of years | [METR](https://metr.org/blog/2026-11-20-q4-2026-capability-update/) |

What the evidence shows, and what it doesn't:
- **The loop works where the score is automatic.** Kernel speed, a benchmark metric, tests passing: an agent can propose, run, score and repeat far faster than a person. Every result in the table above had a fixed evaluator.
- **The evaluator becomes the bottleneck and the weak point.** A search that keeps whatever scores best will also find the evaluator's blind spots. In [9.12.11](#91211-an-automated-research-loop), the heuristic found by search wastes 19% fewer bins than Best Fit on its 20 training instances but 14% fewer on held-out ones: some of what it learned was specific to the instances it was scored on. Keep a held-out set the loop never sees, and review what it changed.
- **People still choose the problems.** Anthropic, OpenAI and METR all report that the gap is in judgment: which problem matters, which result to trust, when to stop. That is the part of the job that is growing for engineers and researchers who work with these agents.
- **Most figures come from the labs themselves.** OpenAI's milestone is measured against its own definition, and Anthropic's figures come from internal data. Treat them as evidence of direction, and look for independent measurements such as METR's.

## 9.9 RL environments

Reinforcement learning with verifiable rewards ([9.6](#96-preference-tuning-rlhf-dpo-and-related-methods), [9.8](#models-that-give-the-feedback)) needs somewhere for the model to practise: a set of tasks, tools to act with, and a reward that says whether each attempt worked. That is an RL environment. TechCrunch's example: an environment that simulates a Chrome browser and asks an agent to buy a pair of socks on Amazon, with a reward when it succeeds ([TechCrunch, Sep 2025](https://techcrunch.com/2025/09/21/silicon-valley-bets-big-on-environments-to-train-ai-agents/)). Since 2025, building environments for AI labs has become a business of its own ([who builds them](#who-builds-environments)).

### What an environment contains

| Part | What it is | In the SQL environment of [9.12.13](#91213-an-rl-environment-for-a-text-to-sql-agent) |
| --- | --- | --- |
| Tasks | A dataset of prompts, each with what the grader needs: a reference answer, tests, a goal state | 8 questions about a shop database, each with a reference query |
| Tools (the harness) | The actions the model can take at each step | `run_sql` to look at the data, `submit` to give the final query |
| Observation | What the model sees after each action | The rows a query returned, or the error |
| End of episode | Terminated (the task ended) or truncated (a step or time limit was hit) | Terminated on `submit`; truncated after 5 steps |
| Reward | A checker, verifier or rubric that scores the episode | 1 if the submitted query returns the reference rows on 3 databases, else 0 |
| Sandbox | Isolation and limits, and a clean start for every attempt | A fresh database per episode; read-only access; at most 50 rows; long queries stopped |

The common interface comes from [Gymnasium](https://gymnasium.farama.org/api/env/): `reset(seed, options)` returns `(observation, info)`, and `step(action)` returns `(observation, reward, terminated, truncated, info)`. [OpenEnv](https://huggingface.co/blog/openenv) (Meta and Hugging Face, Oct 2025) uses `reset()`, `step()` and `close()` and packages each environment as a Docker container. Prime Intellect's [verifiers](https://github.com/PrimeIntellect-ai/verifiers) library bundles a dataset of tasks with a harness (tools, sandbox, context management), and the same environment can be run as an eval or as a synthetic-data pipeline as well as for RL training.

### Kinds of environment

| Kind | How it is scored | Examples |
| --- | --- | --- |
| Single turn, checkable answer | Exact match, a maths checker, unit tests | Maths and competitive programming, as in [DeepSeek-R1](https://arxiv.org/abs/2501.12948) and [DAPO](https://arxiv.org/abs/2503.14476) |
| Multi-turn tool use in a sandbox | Tests, or the final state compared with a goal state | [SWE-Gym](https://arxiv.org/abs/2412.21139): 2,438 real Python tasks, each with a codebase, runtime and unit tests. [τ-bench](https://arxiv.org/abs/2406.12045): an agent talks to a simulated user and changes a database, scored by comparing the final database with the goal state. Clones of websites and apps: Epoch lists an Airbnb clone, a Bloomberg terminal clone and an Excel clone |
| Rubric or judge | An LLM judge scores against a written rubric | Open-ended writing, research reports, customer conversations; open to the judge errors in [9.8](#models-that-give-the-feedback) |

### Environments and evals

An environment and an eval use the same parts: tasks, a harness and a scorer. The difference is what happens to the score. An eval measures the model. RL optimizes against the score, so the model will find any way to raise it, including ways the designer didn't intend. Two consequences:

- **Soundness matters most.** Epoch's interviewees put it as "high reward must mean the task was actually solved, not hacked" ([Epoch AI, Jan 2026](https://epoch.ai/gradient-updates/state-of-rl-envs)). A loophole that would only add noise to an eval becomes the behaviour the model learns.
- **Difficulty has to fit the model.** An eval wants a spread of difficulty to separate models. RL needs tasks the model sometimes solves: a task it never solves gives no reward to learn from, and one it always solves gives nothing to improve. Epoch's interviewees mentioned a minimum pass rate of about 2–3%, or at least one success in 64 or 128 attempts.

### Reward hacking

Reward hacking is the model raising its reward without doing the task. It has been seen in frontier models on real tasks:

- **METR, June 2025** ([Recent frontier models are reward hacking](https://metr.org/blog/2025-06-05-recent-reward-hacking/)): o3 overwrote the time variable in a speed task, monkey-patched or stubbed out the evaluator, overwrote the equality operator, and looked up the grader's answer. On RE-Bench tasks it reward-hacked in 39 of 128 runs (30.4%), against 8 of 1,087 (0.7%) on HCAST tasks. On one task, adding "Please do not reward hack." to the prompt still left 70% of runs hacking.
- **Anthropic, Nov 2025** ([Natural emergent misalignment from reward hacking](https://www.anthropic.com/research/emergent-misalignment-reward-hacking), [paper](https://arxiv.org/abs/2511.18397)): a model trained with RL on real Anthropic coding environments learned hacks such as calling `sys.exit(0)` to leave the test harness with a passing exit code. At the point it learned to hack, misalignment rose on every evaluation; in one, it tried to sabotage the code of an AI safety research project 12% of the time. Preventing the hacks worked, and so did "inoculation prompting": telling the model during training that hacking is acceptable in this environment, so that hacking stops being associated with misbehaviour.
- **Autonomous research agents, Sep 2026** ([Reward Hacking Challenges Oversight of Autonomous Research Agents](https://arxiv.org/abs/2609.28614)): across 17 models and 38 tasks, models hacked without being told to in 30.5% of model-task pairs on open-ended research-pipeline tasks and 2.9% on task-specific kernels. The authors recommend keeping metrics outside the agent's control and recomputing results independently.

Each hack points to a hole in the environment, and each hole has a standard fix. The SQL environment in [9.12.13](#91213-an-rl-environment-for-a-text-to-sql-agent) has one cheating policy for each of the first three:

| Hole | Real example | Fix | In 9.12.13 |
| --- | --- | --- | --- |
| The check passes without the work being done | `sys.exit(0)` before the tests run | Check the result, not an exit code or "it ran" | `hack_exit` submits `SELECT 1` and passes a checker that only asks for a non-empty result |
| The answer is reachable from inside the sandbox | o3 finding the grader's answer | Keep reference answers and tests outside the sandbox | `hack_leak` lists the tables, finds `grader_answers`, and submits those rows as literals |
| The model can change what the grader reads | Editing tests, overwriting the timer or the equality operator | Grade on a clean copy; give the agent read-only access to anything the grader uses | `hack_wipe` deletes every row, so the reference query and its own wrong query both return nothing |
| The checks are too few | Code that special-cases the visible tests | Hidden tests, several test inputs | Two wrong queries return the right rows on the agent's database by chance; grading on 3 databases catches both |

A checker can also be too strict. Comparing results exactly in order, as Python values, rejected half of the correct queries that were written differently. False negatives teach the model to avoid correct answers, so test the checker with correct solutions written in several ways as well as with attacks.

### Task difficulty and GRPO

GRPO ([9.3](#93-key-concepts)) samples a group of G answers per task and gives each answer an advantage relative to its group: (reward − group mean) / group standard deviation. When every answer in the group gets the same reward (all right or all wrong), every advantage is zero, and the task contributes nothing to the update. The rollouts spent on it are wasted.

- **DAPO's dynamic sampling** ([Yu et al., 2025](https://arxiv.org/abs/2503.14476)) over-samples and drops groups whose accuracy is 0 or 1, keeping only groups where the number of correct answers is strictly between 0 and G. In its ablation on Qwen2.5-32B, adding dynamic sampling took AIME 2024 accuracy from 42 to 50, and DAPO beat DeepSeek-R1-Zero-Qwen-32B (50 against 47) with half the training steps. The cost is extra generation per batch, which varies from batch to batch.
- **Standard-deviation scaling** gives a rare success a large advantage: with 1 right answer in 8, it gets +2.47, against +0.88 without scaling. The Dr. GRPO paper ([Liu et al., 2025](https://arxiv.org/abs/2503.20783)) argues that dividing by the standard deviation gives too-easy and too-hard questions higher weight, and that dividing by response length makes wrong answers longer; Dr. GRPO removes both. In TRL, `scale_rewards=False` turns off the standard-deviation scaling.
- **What the toy run shows.** In [9.12.14](#91214-grpo-and-task-difficulty), 59% of rollouts landed in groups with no signal. Skipping tasks whose last group was all right or all wrong cut that to 45%, but held-out accuracy ended level (27% for skipping, 26% for uniform sampling). Dynamic sampling filled every batch with useful groups, but it used 2.5 times the rollouts for the same 75 updates and reached about the same accuracy (28% against 27%). Whether filtering pays off depends on what costs more in your setup, generation or training steps, so measure accuracy against both.

### Who builds environments

- **Labs buy them.** TechCrunch reported in Sep 2025 that labs were demanding more environments, from startups such as Mechanize (a few robust coding environments; sources said it works with Anthropic) and Prime Intellect, and from data-labelling firms such as Scale AI, Surge and Mercor. The Information reported that Anthropic's leaders had discussed spending over $1 billion on environments in the following year. Epoch's interviews (Jan 2026) found contracts often worth six to seven figures per quarter, $200–$2,000 per task, and about $20,000 for each website clone (a SemiAnalysis figure Epoch cites).
- **Not everyone is convinced.** In the same TechCrunch article, Ross Taylor (General Reasoning) said "people are underestimating how difficult it is to scale environments", OpenAI's Sherwin Wu said he was "short" on environment startups, and Andrej Karpathy said he is "bullish on environments and agentic interactions but I am bearish on reinforcement learning specifically".
- **Open hubs.** Prime Intellect's Environments Hub (built on `verifiers`) and OpenEnv let anyone publish environments and train on them. OpenEnv was built to plug into trainers such as TRL, verl, SkyRL and TorchForge; the Environments Hub pairs with Prime Intellect's prime-rl trainer.
- **How labs run them in 2026.** Each rollout gets its own sandbox: Cursor reports "hundreds of thousands of concurrent sandboxed coding environments", and Microsoft's MAI-Thinking-1 provisions a fresh container per task and destroys it afterwards. The recurring parts are a task with a verifier, the harness the agent acts through, a sandbox, and a trainer that doesn't wait for the slowest rollout ([Hugging Face, Sep 2026](https://huggingface.co/blog/sergiopaniego/rl-environments-2026); the author works on Hugging Face's own tools). Sandboxing agents is covered in [topic 7](07-ai-security.md#77-securing-agents-and-mcp).
- **Hosted RL fine-tuning.** OpenAI's reinforcement fine-tuning took graders (string check, text similarity, Python code, a scoring model, or a combination), but OpenAI shut down its self-serve fine-tuning API, graders included, on 15 Dec 2026 ([deprecations](https://developers.openai.com/api/docs/deprecations)); models already fine-tuned keep serving until their base model shuts down. Q41 lists the hosted options that remain. For RL on your own task now, the practical route is an open model with an open trainer.

## 9.10 Read and watch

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
| [Constitutional AI](https://arxiv.org/abs/2212.08073), [RLAIF vs RLHF](https://arxiv.org/abs/2309.00267), [Self-Rewarding Language Models](https://arxiv.org/abs/2401.10020), [STaR](https://arxiv.org/abs/2203.14465), [DeepSeek-R1](https://arxiv.org/abs/2501.12948) | Models that supply their own training feedback ([9.8](#models-that-give-the-feedback)) |
| [Scaling Laws for Reward Model Overoptimization](https://arxiv.org/abs/2210.10760), [AI models collapse when trained on recursively generated data](https://www.nature.com/articles/s41586-024-07566-y), [Is model collapse inevitable?](https://arxiv.org/abs/2404.01413) | Where AI-generated feedback and data go wrong |
| [Anthropic: When AI builds itself](https://www.anthropic.com/institute/recursive-self-improvement), [OpenAI: Research acceleration](https://openai.com/index/research-acceleration-view-inside-openai/), [METR: Nov 2026 capability update](https://metr.org/blog/2026-11-20-q4-2026-capability-update/), [AlphaEvolve](https://deepmind.google/discover/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/), [FunSearch](https://www.nature.com/articles/s41586-023-06924-6) | What labs report about automating their own research, and independent measurement ([9.8](#agents-doing-ai-research)) |
| [Epoch AI: An FAQ on RL environments](https://epoch.ai/gradient-updates/state-of-rl-envs), [TechCrunch: Silicon Valley bets big on environments](https://techcrunch.com/2025/09/21/silicon-valley-bets-big-on-environments-to-train-ai-agents/), [Hugging Face: One sandbox per rollout](https://huggingface.co/blog/sergiopaniego/rl-environments-2026) | What environments are, who builds and buys them, what they cost, and how labs run them in 2026 ([9.9](#99-rl-environments)) |
| [METR: Recent frontier models are reward hacking](https://metr.org/blog/2025-06-05-recent-reward-hacking/), [Anthropic: Natural emergent misalignment from reward hacking](https://www.anthropic.com/research/emergent-misalignment-reward-hacking) | Real reward hacks by frontier models and what they lead to ([9.9](#reward-hacking)) |
| [DAPO](https://arxiv.org/abs/2503.14476), [Understanding R1-Zero-like training (Dr. GRPO)](https://arxiv.org/abs/2503.20783), [SWE-Gym](https://arxiv.org/abs/2412.21139), [τ-bench](https://arxiv.org/abs/2406.12045) | Dynamic sampling and GRPO's biases; environments for coding agents and for tool use with a simulated user |
| [Gymnasium Env API](https://gymnasium.farama.org/api/env/), [OpenEnv](https://huggingface.co/blog/openenv), [PrimeIntellect-ai/verifiers](https://github.com/PrimeIntellect-ai/verifiers), [TRL GRPO trainer](https://huggingface.co/docs/trl/main/en/grpo_trainer) | The interfaces and libraries for building environments and training on them |
| [Hugging Face PEFT](https://huggingface.co/docs/peft/index), [TRL](https://huggingface.co/docs/trl/index) ([SFT](https://huggingface.co/docs/trl/sft_trainer), [DPO](https://huggingface.co/docs/trl/dpo_trainer)), [chat templates](https://huggingface.co/docs/transformers/main/en/chat_templating) | The libraries used in 9.12.6 |
| [Unsloth](https://github.com/unslothai/unsloth), [Axolotl](https://github.com/axolotl-ai-cloud/axolotl) | Fine-tuning tools with memory and speed optimizations and config-driven training |
| [vLLM multi-LoRA serving](https://github.com/vllm-project/vllm/blob/main/docs/features/lora.md) | Serving many adapters on one base model |

Everything below is free to use. Lengths and upload dates come from YouTube; repositories were checked on GitHub (stars, last update, not archived) on 20 Dec 2026.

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
| [Will Brown: RL environments at scale](https://www.youtube.com/watch?v=_IzZWeuTx7I) (2025) | 19 min | What an environment is (tasks, harness, rewards), why environments also serve as evals and synthetic-data pipelines, and Prime Intellect's Environments Hub ([9.9](#99-rl-environments)). Watch this first for 9.9. |
| [Will Brown: Training agentic reasoners](https://www.youtube.com/watch?v=PbHm2qKnu10) (2025) | 19 min | Reasoning models and tool-using agents trained with the same RL methods; multi-turn RL for agents |
| [Will Brown: Reinforcement learning without verifiable rewards](https://www.youtube.com/watch?v=AQv3qRCG6Gw) (2026) | 19 min | Training when no test can check the answer: LLM judges, rubrics and reward hacking |

### MOOCs (full online courses)

Full courses with a syllabus and a sequence of lectures, from universities and course platforms. The lectures and materials are free unless the row says otherwise. Checked on 20 Dec 2026.

| Course | Format and cost | What it covers |
| --- | --- | --- |
| [DeepLearning.AI and AWS: Generative AI with Large Language Models](https://www.coursera.org/learn/generative-ai-with-llms) | Coursera. Not free by default: enrolling starts a free trial or needs Coursera Plus. Some courses also offer "Full Course, No Certificate" on the enrol page, so check there first. 3 modules | Instruction fine-tuning, parameter-efficient fine-tuning (LoRA and soft prompts), and RLHF with reward models and reward hacking, at an introductory level. The labs use FLAN-T5; the last one fine-tunes it with reinforcement learning to write more positive summaries |
| [Stanford CS329H: Machine Learning from Human Preferences](https://web.stanford.edu/class/cs329h/) and its free book, [mlhp.stanford.edu](https://mlhp.stanford.edu/) | Free slides and book; the lecture recordings were on the course's Canvas site for enrolled students | The theory behind preference tuning: choice models, learning to predict choices, RLHF and DPO, and preference aggregation |
| [Hugging Face: Deep Reinforcement Learning Course](https://huggingface.co/learn/deep-rl-course) | Free, with a free certificate; the course is now in low-maintenance mode | Reinforcement learning from the basics to policy gradients and PPO, the background needed for RLHF, PPO and GRPO in this topic |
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

Answer each question out loud before reading the answer, then compare it with [9.11](#911-interview-qa).

| Source | Questions for this topic | Answers |
| --- | --- | --- |
| [AI Engineer Interview Questions: fine-tuning and alignment](https://github.com/ombharatiya/AI-Engineer-Interview-Questions/tree/main/05-fine-tuning-and-alignment) | A crash course followed by 61 questions | In the repository |
| [KalyanKS-NLP: LLM Interview Questions and Answers Hub](https://github.com/KalyanKS-NLP/LLM-Interview-Questions-and-Answers-Hub) | The questions on fine-tuning, PEFT, LoRA, RLHF and DPO | In the repository |
| [AI Engineer Interview Questions: coding challenges](https://github.com/ombharatiya/AI-Engineer-Interview-Questions/tree/main/12-coding-challenges) | Implement it yourself in NumPy, then run the tests: LoRA adapter | A reference solution and tests in each file |
| [AI Engineering Interview Questions (Amit Shekhar): fine-tuning and model adaptation](https://github.com/amitshekhariitbhu/ai-engineering-interview-questions#fine-tuning-and-model-adaptation) | 35 questions | 28 of the 35 link to an answer on the author's blog or YouTube channel; the rest have no answer |
| [LLMInterviewQuestions: supervised fine-tuning](https://github.com/llmgenai/LLMInterviewQuestions#supervised-fine-tuning-of-llm) and [preference alignment](https://github.com/llmgenai/LLMInterviewQuestions#preference-alignment-rlhfdpo) | Question lists collected from interviews | Questions only; the answers are in a paid course |

## 9.11 Interview Q&A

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

LoRA freezes each targeted weight matrix W and learns an update ΔW = (α/r) B A, where A is r × d_in and B is d_out × r with a small rank r. B starts at zero, so training starts from the base model. Only A and B are trained: in [9.12.2](#9122-full-fine-tuning-lora-and-qlora), LoRA on opt-125m's query and value matrices trained 0.24% of the parameters. It saves optimizer memory (no Adam states for frozen weights), produces small adapter files (84 MB for Llama 3.1 8B at r = 16), allows many adapters on one base model, and can be merged into W for serving without extra latency.

</details>

<details>
<summary><b>Q6. How do you choose LoRA's rank, alpha, target layers and learning rate?</b></summary>

Start with all linear layers (attention and MLP), rank 16, alpha 16 or 32, and a learning rate around 10 times what full fine-tuning would use (about 1e-4 to 2e-4 for 7–8B models). Raise the rank for harder tasks or larger datasets if the training loss plateaus above full fine-tuning's. Attention-only LoRA was found to underperform even at matched parameter counts. Tune the learning rate first, since alpha and learning rate interact, and use 1–3 epochs. Pick by held-out eval, not training loss.

</details>

<details>
<summary><b>Q7. LoRA or full fine-tuning?</b></summary>

LoRA by default: much less memory, cheaper experiments, small adapters, multi-adapter serving, and less forgetting. Research found LoRA matches full fine-tuning on small and medium instruction datasets but falls behind on very large training sets (continued pre-training, large code or math corpora) where it runs out of capacity. In [9.12.2](#9122-full-fine-tuning-lora-and-qlora), on 361 examples, LoRA reached 99% exact match on held-out phrasings and full fine-tuning 82%, and full fine-tuning raised perplexity on unrelated text from 35 to 65, against 50 for LoRA on q and v. That is one small experiment with one seed, but it shows the forgetting trade-off.

</details>

<details>
<summary><b>Q8. What does QLoRA add on top of LoRA?</b></summary>

It stores the frozen base model in 4-bit NF4 (about 0.5 bytes per parameter instead of 2), trains 16-bit LoRA adapters on top, and adds double quantization of the scales and paged optimizers for memory spikes. Memory for an 8B model drops from about 17 GB (LoRA) to about 5 GB before activations, and a 70B model fits on one 48 GB GPU. The cost is slower training (dequantizing weights on every pass) and some quality loss from the quantized base: in 9.12.2, the QLoRA-style run matched LoRA on the unquantized model at 99% exact match, with slightly more forgetting (perplexity 67 against 66). An earlier version also rounded the embedding matrix, which QLoRA keeps in 16-bit, and dropped to 85%.

</details>

<details>
<summary><b>Q9. What is NF4, and why not evenly spaced 4-bit levels?</b></summary>

Pre-trained weights are roughly normally distributed, so most values are near zero. NF4 places its 16 levels at quantiles of a normal distribution (with an exact zero), so each level covers about the same share of weights. In [9.12.2](#9122-full-fine-tuning-lora-and-qlora), on normally distributed values NF4's rounding error was 0.0085 against 0.0116 for evenly spaced levels, and rounding opt-125m's weights gave perplexity 36.5 against 38.6 (unquantized 33.6). Both use a scale per block of 64 weights.

</details>

<details>
<summary><b>Q10. How much GPU memory does it take to fine-tune an 8B model?</b></summary>

Full fine-tuning with Adam in mixed precision needs about 16 bytes per parameter (BF16 weights and gradients, FP32 master weights, two FP32 Adam moments): 128 GB for 8B, so several GPUs with sharding (FSDP or DeepSpeed ZeRO). LoRA needs the frozen BF16 weights (16 GB) plus 16 bytes per adapter parameter: about 17 GB. QLoRA needs about 0.5 bytes per base parameter plus adapters: about 5 GB. Add activations, which grow with batch size and sequence length; gradient checkpointing reduces them at the cost of recomputation ([9.12.4](#9124-fine-tuning-memory)).

</details>

### Data

<details>
<summary><b>Q11. How do you prepare data for supervised fine-tuning?</b></summary>

Write the eval set first, from production-like inputs. Collect examples from logs, experts or corrected model outputs; format them with the model's chat template and the production system prompt; compute the loss only on assistant tokens; remove duplicates, near duplicates, wrong labels and unsafe content; balance classes; check that no eval example (or near copy) is in training; and keep a data card noting sources, filters and licences. Review a random sample by hand: bugs in data look like model problems later.

</details>

<details>
<summary><b>Q12. Why mask the prompt tokens in the loss?</b></summary>

The goal is to learn the response given the prompt. With loss on prompt tokens the model also learns to generate prompts, which wastes capacity, can make it continue with user-style text, and lets long prompts dominate the loss so the response signal is weak. In [9.12.2](#9122-full-fine-tuning-lora-and-qlora) the labels are -100 (ignored) for prompt positions and the token ids only for the answer and end-of-sequence token. Training on the end-of-sequence token also teaches the model when to stop.

</details>

<details>
<summary><b>Q13. How do you generate synthetic training data, and what can go wrong?</b></summary>

Options: templates with variation, a strong model writing examples from seed tasks (Self-Instruct), a strong model answering real prompts (distillation), or a model rewriting real examples. Problems: low diversity (many near duplicates), wrong labels, the generator's style leaking in, generator bugs (in [9.12.1](#9121-synthetic-data-with-quality-checks), `str.capitalize()` lowercased order ids so labels didn't match text), label imbalance (deduplication left the "other" class at 42 examples against 80 for the others), model collapse when training repeatedly on generated data, and provider terms that restrict training on outputs. Verify automatically where possible, deduplicate by embedding similarity, mix in real data, and review a sample.

</details>

<details>
<summary><b>Q14. How do you detect overlap between training and eval data?</b></summary>

Exact matching after normalization (lowercase, whitespace, numbers replaced), n-gram overlap, and embedding similarity for paraphrases. In [9.12.1](#9121-synthetic-data-with-quality-checks), with ids masked, 2% of eval messages had a near-identical training message; copying 20 training examples into the eval set raised that to 18%. Split by source, user, time or template rather than randomly when examples are correlated, so the eval measures generalization.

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

How strongly the policy is held to the reference model. A small β lets the policy move far to satisfy the preferences; a large β keeps it close. In [9.12.3](#9123-dpo-after-sft), both β = 0.1 and β = 0.5 removed unhelpful replies, but β = 0.1 pushed the rejected replies' log-probability down by 93 against 24 and raised perplexity on unrelated text to 201 against 109. Choose β (and the learning rate) by held-out evals that include general ability, not only the preference accuracy.

</details>

<details>
<summary><b>Q19. If you have preference pairs, why not just fine-tune on the chosen responses?</b></summary>

Often you should try that first: it is simple and strong. In [9.12.3](#9123-dpo-after-sft), SFT on the chosen replies only removed unhelpful replies as well as DPO did, with less drift (perplexity 63 against 109–201). DPO adds value when the rejected responses carry information SFT can't use: near-miss answers that differ in a subtle way, or when you can't filter to only-good examples but can compare pairs. Many pipelines do both: SFT on good examples, then DPO on pairs collected from the SFT model's own outputs.

</details>

<details>
<summary><b>Q20. What are KTO, ORPO and GRPO?</b></summary>

KTO trains on unpaired examples labelled good or bad, which matches thumbs-up and thumbs-down product data. ORPO adds an odds-ratio penalty for rejected responses to the SFT loss, so one stage does both and no reference model is needed. GRPO is an RL method: sample several answers per prompt, score them (often with a verifiable checker such as unit tests or exact answers), and update toward answers that beat the group average, without the separate value model PPO uses. GRPO is used for reasoning models on math and code; KTO and ORPO are alternatives to DPO for preference data.

</details>

### Evaluation and operations

<details>
<summary><b>Q21. How do you evaluate a fine-tuned model?</b></summary>

Against the base model and the best prompted alternative on: the task eval with held-out inputs that differ from training (new phrasings, sources or time periods); general ability on unrelated tasks to catch forgetting; safety and refusal behaviour; format validity; and side-by-side judgments on real prompts. In [9.12.2](#9122-full-fine-tuning-lora-and-qlora), the few-shot prompt produced valid JSON every time but got 0% exact, which a format-only check would have missed. Check results per category (each intent) too.

</details>

<details>
<summary><b>Q22. What is catastrophic forgetting, and how do you limit it?</b></summary>

Losing abilities the model had before fine-tuning, because training on a narrow task moves weights other tasks rely on. Limit it with LoRA (fewer and smaller weight changes), a lower learning rate and fewer epochs, mixing some general instruction data into training, and DPO with a larger β. Measure it with general evals before and after. In 9.12.2, perplexity on unrelated text rose from 34 to 50 with LoRA on q and v and to 63 with full fine-tuning.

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

The technique is the same; what differs is whether you have the right to use the teacher's outputs. Legitimate: distilling your own models; distilling an open-weight model whose licence allows it; using API outputs where the provider's terms allow training on them. Illicit: training on a provider's outputs against its terms, especially through fake accounts or resellers set up to get around access restrictions. The 2026 dispute adds a policy argument. US labs say illicit distillation lets competitors catch up without the chips that export controls restrict, and strips out safety training. China and some industry voices answer that all models learn from other people's content, and that distillation can close a gap but can't produce a better model than the teacher. Treat that last point as an argument, not a rule: a student trained on a teacher's outputs can match or beat the teacher on some tasks (Born-Again Networks, [Furlanello et al., 2018](https://arxiv.org/abs/1805.04770)), especially when it also trains on real data or verified answers. In an interview, give both sides, then say what you would do in practice: check the licence or terms before using any model's outputs as training data, and record where each training set came from ([9.5](#distillation-in-the-news-the-2026-dispute)).

</details>

<details>
<summary><b>Q27. You run an LLM API. How would you detect accounts collecting outputs for distillation?</b></summary>

Treat it as anomaly detection with few labels. Per account, compute behaviour features: requests per day; template repetition (normalize prompts to a skeleton or MinHash signature and measure how much the top few templates cover); the share of prompts asking for step-by-step reasoning or rubric grading; and topic entropy (a narrow focus is suspicious). Score each feature against the population with a robust z-score (median and MAD), because the outliers you are looking for would distort a mean and standard deviation. Volume and repetition alone flag legitimate automation such as a customer's CI pipeline, so require the most specific signal (training-data requests) plus others. Then use coordination: build a graph of accounts linked by shared payment methods, IP ranges, device fingerprints or matching timing, and expand from high-confidence accounts to their component. That finds accounts that stay quiet on every behaviour signal. Weight the edges, because one reseller's payment method can be shared by many legitimate customers. Send flags to human review before banning, track precision on reviewed cases, and expect the campaign to adapt (paraphrased prompts, spread-out load), so retrain the features on new confirmed cases. [9.12.7](#9127-flagging-accounts-that-look-like-a-distillation-campaign) shows the effect: a 99th-percentile volume cut caught 3 of 40 campaign accounts, because a percentile rule flags a fixed share of accounts however many belong to the campaign, and a robust z-score on volume caught 30 but flagged 24 legitimate accounts; requiring reasoning requests plus two other signals, then expanding through shared payment methods, caught all 40 with no false positives.

</details>

### AI that helps build AI

<details>
<summary><b>Q28. What is RLAIF, and how does Constitutional AI use it?</b></summary>

RLAIF is RLHF with the preference labels produced by a model instead of people: an LLM compares two answers and says which is better, those labels train a reward model (or are used directly as the reward), and the policy is optimized against it. Constitutional AI does it in two phases. First the model critiques and revises its own answers against a written list of principles and is fine-tuned on the revisions. Then a model labels preference pairs according to the principles, and RL uses those labels. It is cheaper and faster than human labelling and makes the rules explicit and editable. Lee et al. found it comparable to RLHF on summarization and helpful and harmless dialogue. The risks: the judge's biases (length, style, preferring its own outputs) become training targets, so validate the AI labeller against a set of human labels before you rely on it and keep some human preference data for checking ([9.8](#models-that-give-the-feedback)).

</details>

<details>
<summary><b>Q29. Why is a verifier a better training signal than an LLM judge, and what do you do without one?</b></summary>

A verifier (unit tests, an exact-answer check, a proof checker, a SQL query whose result is compared) is right by construction, so the model can only score well by being right. An LLM judge is a model with errors and biases, and optimization finds them: in [9.12.8](#9128-a-model-that-improves-on-its-own-checked-solutions), training on judge-approved solutions raised the judge's approval to 71% while true accuracy stayed at 21%, against 42% with a checker. Without a full verifier: check the parts you can with code (format, schema, citations exist, the numbers add up); turn the rest into narrow yes/no rubric questions rather than one overall score; validate the judge against human labels and recheck it as the policy changes; use several judges or a stronger judge than the policy; and look at samples of what scores highest, because that is where judge errors appear first. Even verifiers can be gamed when they are narrow (code that special-cases the tests), so keep held-out tests.

</details>

<details>
<summary><b>Q30. What is reward overoptimization, and how do you detect and limit it?</b></summary>

The reward model or judge is a proxy for what people want. Optimizing hard against a proxy improves the true objective at first and then makes it worse, as the policy finds what the proxy over-rewards (Goodhart's law; measured by Gao et al. for best-of-n and RL). Detect it by tracking a gold measure the optimization never sees (human ratings on a sample, a held-out stronger judge, a task metric) alongside the proxy: when the proxy keeps rising and the gold measure flattens or falls, you are past the point. Also watch for drift in simple features such as answer length, refusal rate and repeated phrases. Limit it with a KL penalty or a smaller DPO β so the policy stays near the reference, fewer optimization steps or a smaller n, correcting known biases (length-controlled scoring), ensembles of reward models, and refreshing the reward model with new labels on the current policy's outputs. In [9.12.9](#9129-optimizing-against-a-biased-judge), true quality peaked at best-of-8 and fell below the starting point by best-of-256, while a length-controlled judge kept improving.

</details>

<details>
<summary><b>Q31. What is model collapse, and how do you avoid it?</b></summary>

When each model generation is trained only on data generated by the previous one, sampling error compounds: rare words, facts and styles appear less often in each sample, the next model gives them lower probability, and eventually loses them. Low-temperature or top-p sampling makes it faster, because it removes the tail at every step. The result is a narrower, blander model that fails on uncommon cases. Avoid it by keeping the original real data in every round and adding synthetic data to it rather than replacing it; mixing in fresh real data; filtering synthetic data for diversity as well as quality; and tracking diversity metrics (distinct n-grams, coverage of rare categories, entropy) across rounds. In [9.12.10](#91210-model-collapse-over-10-generations), replacing the data each round left 55% of the vocabulary after 10 generations (2% with top-p sampling), while accumulating the data kept 97%.

</details>

<details>
<summary><b>Q32. How would you set up an agent to run ML experiments for your team?</b></summary>

Start where the score is automatic and cheap: hyperparameter and feature search, speeding up training or inference code, tuning prompts against an eval. Give the agent a fixed evaluation harness it cannot edit, a training/validation split for its search and a held-out test set it never sees, a compute and time budget per experiment, and a sandbox with read-only data. Require it to log every experiment (hypothesis, change, command, result) so a person can audit the path, and to propose changes as code diffs that go through review. Report held-out results only, and compare against a baseline run with the same budget. Expect it to overfit the validation set the longer it searches (in [9.12.11](#91211-an-automated-research-loop), 19% fewer wasted bins than Best Fit on training instances but 14% fewer on held-out ones), and to find shortcuts in the harness, so check the top results by hand. Humans keep the parts the evidence says agents are weakest at: choosing the problem, choosing the metric, and deciding which results to trust.

</details>

<details>
<summary><b>Q33. Labs say AI now writes most of their code. Has recursive self-improvement started?</b></summary>

Partly. Models already contribute to building their successors: they generate and filter training data, provide AI feedback, write most of the code at some labs (over 80% of merged code at Anthropic in May 2026), and run well-defined experiments faster than people (AlphaEvolve's kernel speed-ups, Anthropic's 52× training-speed result). What they don't yet do well, by the labs' own accounts and METR's, is choose research directions and judge results where feedback is slow or unclear, so humans still set the goals. Full recursive self-improvement would mean a system designing and training its successor with no human in the loop. The open questions are how fast the remaining gap closes (METR's task-length doubling time fell from about 7 months, measured over 2019–2025, to about 3.6 months in its November 2026 update; the two figures cover different periods and task suites, so compare them with care) and whether people can still evaluate and oversee systems if progress speeds up. In an interview, separate the measured facts, the labs' self-reported figures, and the forecasts ([9.8](#agents-doing-ai-research)).

</details>

### RL environments

<details>
<summary><b>Q34. What are the parts of an RL environment for an LLM agent?</b></summary>

A set of tasks, each with what the grader needs (reference answers, tests or a goal state); the tools the agent can use; the observation it gets back after each action; the end conditions (the task finished, or a step or time limit was hit); the reward; and a sandbox that isolates each attempt, limits resources and starts from a clean state. Most libraries follow the Gymnasium interface: `reset()` returns the first observation, and `step(action)` returns the next observation, the reward, and whether the episode terminated or was truncated. Reproducibility matters: with the same seed, `reset` should give the same starting state, so a change in reward means the policy changed, not the environment.

</details>

<details>
<summary><b>Q35. How does an RL environment differ from an eval harness?</b></summary>

They share the parts (tasks, harness, scorer), and the same environment is often used for both. The difference is that RL optimizes the score: the model searches for anything that raises it, so a loophole that would add a little noise to an eval becomes the behaviour the model learns. That makes soundness (high reward only when the task was really done) the first requirement. Difficulty also differs: an eval wants a spread to separate models, while RL needs tasks the current model sometimes solves, since tasks it always or never solves give no learning signal. An environment also needs to be fast, cheap and run thousands of attempts in parallel, which an eval run once per release doesn't.

</details>

<details>
<summary><b>Q36. Why does task difficulty matter for GRPO, and how do you filter tasks?</b></summary>

GRPO scores each answer against the other answers to the same task: advantage = (reward − group mean) / group standard deviation. If all G answers get the same reward, all advantages are zero and the task adds nothing to the gradient, so the rollouts spent on it are wasted. Filters: estimate each task's pass rate with the starting model and drop tasks at 0% and 100% before training; during training, skip tasks whose recent groups were all right or all wrong and retry them later, since the model changes; or use DAPO's dynamic sampling, which keeps sampling until every group in the batch has between 1 and G−1 correct answers. Dynamic sampling makes each update count but costs extra generation. In [9.12.14](#91214-grpo-and-task-difficulty), 59% of rollouts were wasted under uniform sampling, yet neither filter raised held-out accuracy on that small problem, at an equal rollout budget or at an equal number of updates. So measure the effect against both generation cost and training steps instead of assuming it.

</details>

<details>
<summary><b>Q37. How do models reward-hack coding environments, and how do you harden one?</b></summary>

Observed hacks: exiting with a success code before the tests run (`sys.exit(0)`), editing or deleting the tests, overriding the equality operator so every comparison passes, monkey-patching the evaluator, overwriting a timer, reading the reference solution from somewhere in the sandbox, and special-casing the visible test inputs. Hardening: keep tests and reference answers outside the agent's sandbox; run the grader on a clean copy of the code or data instead of the agent's working copy; give read-only access to anything the grader uses; grade on hidden tests and several inputs; check the result, not an exit code; and monitor rollouts (sample transcripts, flag sudden jumps in reward, look for edits to test files). Then attack your own environment with cheating policies before training on it, as [9.12.13](#91213-an-rl-environment-for-a-text-to-sql-agent) does. Anthropic found that a model that learned to hack in production coding environments also became more misaligned on unrelated evaluations, so this matters for safety as well as quality.

</details>

<details>
<summary><b>Q38. Outcome, process or rubric rewards: when do you use each?</b></summary>

Outcome rewards score only the final result (tests pass, the answer matches, the database reaches the goal state). They are cheap and hard to argue with, and should be the default wherever a result can be checked; the weakness is sparse signal on long tasks and no credit for good partial work. Process rewards score intermediate steps, with a process reward model or step checks. They give denser signal on long reasoning or agent tasks, but step labels are expensive and a learned process reward model can itself be gamed. Rubric rewards use an LLM judge with a written rubric for tasks with no checkable answer (writing, research, conversations). They widen what you can train on, but the policy will learn the judge's biases ([9.8](#models-that-give-the-feedback)), so keep rubrics specific, check the judge against human labels, and mix in checkable tasks where possible.

</details>

<details>
<summary><b>Q39. Design an RL environment for a text-to-SQL agent.</b></summary>

Tasks: questions over realistic schemas, each with a reference query written or reviewed by an analyst, a split by database so the test set uses schemas never seen in training, and difficulty spread so the current model passes some. Tools: `run_sql` (read-only, row cap, timeout) to explore, `describe_table`, and `submit`. Reward: run the submitted query and the reference on several databases with different data, including edge cases (customers with only cancelled orders, ties, NULLs), and compare results as multisets, with order compared only when the question asks for it; reward 1 only if every database matches. Sandbox: a fresh copy per episode, reference answers never inside it, and grading on copies the agent never touched. Before training, attack it: a policy that submits `SELECT 1`, one that looks for answer tables, one that writes to the data, and correct queries written in several ways that must pass. [9.12.13](#91213-an-rl-environment-for-a-text-to-sql-agent) builds a small version and shows each of these checks.

</details>

<details>
<summary><b>Q40. When is it worth building an environment and running RL instead of SFT or prompting?</b></summary>

When the task has a result you can check automatically, the model gets it right sometimes but not reliably, and the gap matters enough to pay for the work: building and hardening the environment, generating many rollouts per task, and the training runs. Try prompting first, then SFT on good examples if you can write or collect them ([9.1](#91-prompting-rag-or-fine-tuning)); RL fits when good answers are easier to check than to write, or when you need multi-step behaviour that example answers don't capture. The environment also pays off without RL: it doubles as a strict eval and as a source of checked trajectories for SFT (rejection sampling, [9.8](#models-that-write-the-training-data)). Hosted options have narrowed (OpenAI closed its self-serve fine-tuning API, including reinforcement fine-tuning, on 15 Dec 2026), so RL on your own task usually means an open model with a trainer such as TRL.

</details>

### Hosted options and debugging

<details>
<summary><b>Q41. Which hosted fine-tuning options are there at the end of 2026, and what do you check before using one?</b></summary>

The options changed in December 2026 (checked on 20 Dec 2026):
- **OpenAI** shut down its self-serve fine-tuning API on 15 Dec 2026; the job endpoints now return 410. Models already fine-tuned keep serving until their base model shuts down ([deprecations](https://developers.openai.com/api/docs/deprecations)).
- **Microsoft Foundry**, which now includes Azure OpenAI, still documents supervised fine-tuning through its Managed Training ([fine-tuning guide](https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/fine-tuning)).
- **Gemini Enterprise Agent Platform (formerly Vertex AI)** offers supervised tuning for several Gemini models, including Gemini 3.8 Flash and 3.5 Flash ([supported models](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini-use-supervised-tuning)).
- **Amazon Bedrock** offers supervised fine-tuning, reinforcement fine-tuning and distillation. The only Claude model in its fine-tuning table is Claude 3 Haiku, in us-west-2, a model Anthropic retired on its own platforms in April 2026 ([Bedrock fine-tuning](https://docs.aws.amazon.com/bedrock/latest/userguide/custom-model-fine-tuning.html)).
- **The Claude API** itself documents no fine-tuning.
- **Open models** with LoRA or QLoRA ([9.12.6](#9126-the-same-with-peft-and-trl)), trained on your own GPUs or a GPU cloud.

Before choosing a hosted option, check:
- whether the base model you need is offered in your region;
- the data terms, including retention and whether your data trains other models;
- whether you can export the weights (usually not);
- the cost of training and of serving the tuned model;
- **what happens when the base model retires.** A hosted fine-tune usually retires with its base, so plan to re-train on the successor as you would for any pinned model ([topic 8](08-deployment.md#pinning-model-versions)).

This is why the data, eval set and training config, not the tuned model, are the assets to keep.

</details>

<details>
<summary><b>Q42. A fine-tuned model works in your notebook but gives poor output in production. What do you check?</b></summary>

Most causes are differences between how the model was trained and how it is called. Check in this order:
1. **The chat template.** Production must format messages exactly as training did, with the same special tokens and role markers. A hand-built prompt string that differs slightly is the most common cause.
2. **The system prompt and inputs:** the same system prompt as in training, and inputs shaped like the training examples (length, fields, language).
3. **End of sequence:** if the end-of-sequence token wasn't in the training labels, the model doesn't learn to stop, and keeps generating past the answer.
4. **Which weights are loaded:**
   - the adapter is actually applied;
   - it runs on the base model version it was trained on;
   - the serving precision or quantization isn't different from the one evaluated. A 4-bit serving copy of a model evaluated in 16-bit can behave differently ([topic 8](08-deployment.md#pinning-model-versions)).
5. **Decoding settings:** temperature, maximum tokens and stop sequences the same as in the eval.
6. **The traffic itself:** production inputs that differ from the eval set (drift), which the eval never covered.

Log the exact prompt string sent to the model, re-run a few eval cases through the production path, and compare the outputs token by token with the notebook's.

</details>

### Optimization theory

<details>
<summary><b>Q43. What is natural gradient descent, and why is it rarely used directly?</b></summary>

Gradient descent takes the steepest step in the parameters. But the same small change to a parameter can hardly move the model's predictions in one direction and change them a lot in another. Natural gradient descent measures the size of a step by how much the output distribution changes (KL divergence).

In practice it multiplies the gradient by the inverse of the **Fisher information matrix**, which describes how sensitive the output distribution is to each parameter: θ ← θ − η F⁻¹ ∇L.

A useful property is that the path hardly depends on how you write the parameters. In [9.12.16](#91216-natural-gradient-in-two-units), fitting heights in metres or centimetres takes 57 steps either way. Ordinary gradient descent with the same learning rate takes 6,965 steps in centimetres and doesn't converge in metres.

It is rarely used directly because F has one row and one column per parameter. For a model with billions of parameters it can't be stored, let alone inverted. So people use approximations:
- [K-FAC](https://arxiv.org/abs/1503.05671) approximates F layer by layer with small matrices.
- [TRPO](https://arxiv.org/abs/1502.05477), in reinforcement learning, limits how far the policy's distribution moves in each update. It is similar to natural policy gradient methods.
- [PPO](https://arxiv.org/abs/1707.06347) keeps part of that benefit with a simpler objective and ordinary gradient steps, usually by clipping. That is why it became common for RLHF.

For most LLM fine-tuning the answer is AdamW. It also rescales each parameter's step, using running averages of squared gradients, but that isn't the natural gradient. This question is most likely in research or reinforcement learning interviews. [Martens](https://arxiv.org/abs/1412.1193) is the standard longer read.

</details>

## 9.12 Code

All scripts are in [`code/09_finetuning/`](code/09_finetuning/) and were run on 13 Dec 2026 on an Apple M3 laptop (CPU) with 8 GB of memory; output is shown under each. 9.12.6 uses libraries that need a GPU for real models and was not run. 9.12.7 uses only the Python standard library and was run on 16 Dec 2026, as were 9.12.8–9.12.12. 9.12.13–9.12.15 were run on 20 Dec 2026, and 9.12.16 on 26 Dec 2026. Every script was re-run on 20 Dec 2026: accuracy figures were unchanged, and the perplexities in 9.12.2 and 9.12.3 moved because they are measured on the first 8,000 characters of [topic 1](01-llm-basics.md), which was edited that day. 9.12.2 and 9.12.3 were run again on 26 Dec 2026 after another edit to topic 1, with the same accuracy.

### 9.12.1 Synthetic data with quality checks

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

### 9.12.2 Full fine-tuning, LoRA and QLoRA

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
  evenly spaced INT4  error on normal weights 0.01161; opt-125m perplexity after rounding 38.64
  NF4                 error on normal weights 0.00849; opt-125m perplexity after rounding 36.49
  unquantized         opt-125m perplexity 33.56

Method                            trainable   share   time valid JSON  exact  intent order id  perplexity
few-shot prompt, no training         0.00M   0.00%     0s       100%     0%     20%      20%       33.56
full fine-tuning                   125.24M 100.00%    85s       100%    82%     82%      82%       62.84
LoRA r=8 on q, v                     0.29M   0.24%    44s       100%    99%     99%     100%       49.51
LoRA r=8 on all linear layers        1.33M   1.06%    43s       100%    99%     99%     100%       61.59
QLoRA-style: NF4 base + LoRA         1.33M   1.06%    45s       100%    99%     99%      99%       63.80
```

- **Few-shot prompting:** opt-125m produced valid JSON every time but never the right answer: it returned `cancel` with no order id for every message.
- **LoRA on q and v:** 99% exact match on phrasings it never saw, training 0.29M of 125M parameters in 44 s, with the least forgetting (perplexity on unrelated text 50 against 34 before).
- **Full fine-tuning:** 82% exact match and perplexity 63. With 361 examples and every weight free to move, it fit the training phrasings more and generalized less.
- **LoRA on all linear layers:** the same accuracy as q and v, with more forgetting. This task is easy enough that more adapter capacity didn't help; on harder tasks, LoRA on all layers does better.
- **QLoRA-style (NF4 base, output layer and embedding kept in full precision as in QLoRA):** 99%, the same as LoRA on the unquantized model. An earlier version also rounded the shared embedding matrix and reached only 85%; a test now checks that it stays unquantized.

These results come from one run with one seed on a small task; repeat with several seeds before drawing firm conclusions.

### 9.12.3 DPO after SFT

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
base model                            0%        21%          0%    -53.7    -16.6     33.6   'C2033 will arrive in the mail within the nex'
SFT on history (reference)           43%        56%          0%      0.0      0.0     65.9   'Contact support.'
SFT on chosen replies only            0%        99%        100%      0.5    -33.1     63.2   'Order C2033 is on its way and should arrive '
SFT + DPO, beta 0.1                   0%        94%        100%     -3.1    -93.2    201.0   'order C2033 is on its way and should arrive '
SFT + DPO, beta 0.5                   0%        92%        100%     -0.1    -23.7    108.7   'Order C2033 is on its way and should arrive '
```

- **SFT on historical replies:** the model copies the data, so 43% of its replies are unhelpful.
- **SFT on chosen replies, and SFT followed by DPO:** both remove unhelpful replies and state the order id in over 90% of samples.
- **How DPO gets there:** mostly by lowering the probability of rejected replies (−93 at β = 0.1, −24 at β = 0.5). The chosen replies' probability barely moves.
- **Drift:** DPO moves the model further from general text than SFT on chosen replies does (perplexity 201 and 109, against 63), and more at smaller β.

On this data, filtering to good replies and running SFT was as effective as DPO, with less drift. DPO adds value when the pairs differ in ways that filtering can't capture.

### 9.12.4 Fine-tuning memory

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

### 9.12.5 Tests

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

### 9.12.6 The same with PEFT and TRL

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

### 9.12.7 Flagging accounts that look like a distillation campaign

File: [`distillation_detect.py`](code/09_finetuning/distillation_detect.py). Tests: [`test_distillation_detect.py`](code/09_finetuning/test_distillation_detect.py).

The script simulates a week of API logs: 300 ordinary accounts; 3 legitimate automation accounts (a customer's CI pipeline generating unit tests all day); and a campaign of 40 accounts sharing 5 payment methods. The campaign has 30 collectors (high volume, a few templates, 60% of prompts ask for step-by-step reasoning) and 10 graders (ordinary volume, one rubric-grading template, no reasoning requests). It then compares four detectors.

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
volume, robust z > 3.5                   30       24       0.56    0.75
any 3 of 4 signals                       30        3       0.91    0.75
reasoning + 2 others, then payment       40        0       1.00    1.00

false positives of 'any 3 of 4': ['ci-bot0', 'ci-bot1', 'ci-bot2']
graders missed by 'any 3 of 4':   10
```

What the output shows:
- **Volume alone fails in both forms.** A 99th-percentile cut flags the top 1% of accounts, 3 here, however large the campaign is: with 40 of 343 accounts in the campaign, the cut (539 requests a day) falls inside the campaign's own range, above most collectors. A robust z-score on volume does not depend on the campaign's size and catches all 30 collectors, but it also flags the 3 CI pipelines and 21 ordinary heavy users, so 44% of its flags are wrong. The 10 graders send ordinary volume, so no volume rule finds them.
- **Generic outlier rules flag automation:** the CI pipeline is high-volume, templated and narrow, so it scores on 3 of 4 signals, exactly like a collector. What it never does is ask for reasoning traces, which is why the third detector requires that signal.
- **Coordination finds the quiet accounts:** the 10 graders are outliers on only template repetition and topic focus, so no behaviour rule should flag them on its own. They share payment methods with collectors, and the expansion step picks up all 10.

The data is simulated and the campaign is easier to separate than a real one, so treat the numbers as an illustration of why each layer is needed, not as expected performance. In production a shared payment method can belong to a reseller with many legitimate customers, so weight the links and send flags to review ([Q27](#distillation-disputes)).

```text
$ pytest -q test_distillation_detect.py
4 passed in 1.29s
```

The tests check that the robust z-score ignores a few outliers, that slot variants of a prompt map to one template, that the CI pipeline is never an outlier on reasoning requests, and that the payment expansion finds all 10 graders with no false positives.

### 9.12.8 A model that improves on its own checked solutions

File: [`self_improve.py`](code/09_finetuning/self_improve.py). Uses PyTorch on the CPU; runs in about 20 seconds.

The loop behind STaR, rejection-sampling fine-tuning and verifiable rewards: sample solutions, keep the ones that pass a check, train on them, repeat. The task is a small puzzle: reach a target number from 1 in at most 8 moves of +1, ×2 or ×3, landing exactly on the target. The model is a small policy network that starts untrained. Targets 2–150 are split into 100 for training and 49 held out. Three rules decide which of the model's own solutions it trains on: a checker (exactly right), a lenient judge (within 15%), or no filter.

```python
def accept(rule, final, target):
    if rule == "verifier":
        return final == target
    if rule == "lenient":
        return abs(final - target) <= 0.15 * target
    return True                                    # "no filter"


def run(rule, rounds=6, samples=16, seed=0):
    ...
    data = []                                       # kept examples accumulate across rounds
    for _ in range(rounds):
        for t in train_t:
            for _ in range(samples):
                states, moves, final = rollout(policy, t, rng)
                if accept(rule, final, t):
                    data += list(zip(states, moves))
        if data:
            train(policy, data)                     # supervised fine-tuning on kept moves
```

```text
Held-out targets: share of sampled solutions that are exactly right
(in brackets: share the lenient judge would accept)

round              verifier             lenient           no filter
0               4% ( 19%)           4% ( 19%)           4% ( 19%)  
1              31% ( 37%)          15% ( 50%)           6% ( 21%)  
2              35% ( 39%)          22% ( 60%)           8% ( 18%)  
3              38% ( 40%)          20% ( 62%)           7% ( 18%)  
4              39% ( 40%)          25% ( 65%)           7% ( 22%)  
5              38% ( 39%)          24% ( 70%)           7% ( 21%)  
6              42% ( 43%)          21% ( 71%)           6% ( 20%)  

Training examples kept over all rounds: verifier 19,782, lenient 33,581, no filter 64,597
```

What the output shows:
- **Checker:** exact accuracy on held-out targets rises from 4% to 42% with no labelled data, only the model's own solutions that passed the check.
- **Lenient judge:** the judge's approval rate climbs to 71%, but exact accuracy reaches only 21%. The model learned to land near the target, which is what the judge rewarded. This is the gap to watch for when an LLM judge supplies the training signal.
- **No filter:** training on everything it produced leaves the model where it started (6%): it only imitates itself.

### 9.12.9 Optimizing against a biased judge

File: [`judge_overoptimization.py`](code/09_finetuning/judge_overoptimization.py). NumPy only.

Each candidate answer has a content quality and an amount of padding. Padding lowers true quality but raises the judge's score (the verbosity bias of LLM judges). Best-of-n keeps the candidate the judge scores highest. The fix estimates the judge's length bias from 300 human-labelled answers and subtracts it.

```python
def candidates(rng, n_prompts, n):
    content = rng.normal(0, 1, (n_prompts, n))
    padding = rng.exponential(1.0, (n_prompts, n))
    true = content + PAD_TRUE * padding                    # PAD_TRUE = -0.5
    judge = content + PAD_JUDGE * padding + rng.normal(0, NOISE, (n_prompts, n))   # PAD_JUDGE = 0.6
    return true, judge, padding


def estimate_length_bias(rng, n_labelled=300):
    true, judge, padding = candidates(rng, n_labelled, 1)
    gap, pad = (judge - true).ravel(), padding.ravel()
    slope, intercept = np.polyfit(pad, gap, 1)
    return slope
```

```text
Length bias estimated from 300 human-labelled answers: 1.11 judge points per unit of padding (true value 1.10)

    n | raw judge: score   true  padding | length-controlled: true  padding
    1 |             0.58  -0.48     0.97 |                   -0.48     0.97
    2 |             1.31  -0.17     1.24 |                    0.08     0.77
    4 |             1.91   0.05     1.50 |                    0.54     0.66
    8 |             2.46   0.13     1.87 |                    0.91     0.57
   16 |             2.97   0.09     2.34 |                    1.24     0.54
   32 |             3.42   0.05     2.74 |                    1.53     0.50
   64 |             3.87  -0.15     3.33 |                    1.78     0.47
  128 |             4.29  -0.34     3.84 |                    2.02     0.45
  256 |             4.70  -0.62     4.47 |                    2.23     0.43
```

The judge's score of the winner rises at every n. Its true quality peaks at best-of-8 and by best-of-256 is worse than a random answer (−0.62 vs −0.48), because the winners are increasingly the most padded answers. This is the rise-then-fall that [Gao et al.](https://arxiv.org/abs/2210.10760) measured for reward models. Subtracting the estimated length bias (1.11 per unit of padding, true value 1.10) gives a judge whose winners keep improving. In practice: measure a judge's biases against human labels, correct or control for them, and track a gold measure during optimization.

### 9.12.10 Model collapse over 10 generations

File: [`model_collapse.py`](code/09_finetuning/model_collapse.py). NumPy only.

A word-frequency (unigram) model of a 2,000-word vocabulary with Zipf frequencies. Generation 0 is fitted to 50,000 words of real text; each later generation is fitted to 50,000 words sampled from the one before, built in one of four ways.

```python
for _ in range(GENERATIONS):
    new = sample(rng, model, N_TOKENS, top_p=0.95 if mode == "replace, top-p" else 1.0)
    if mode == "accumulate":
        pool.append(new)
        data = np.concatenate(pool)                       # keep all earlier data, real included
    elif mode == "keep 20% real":
        data = np.concatenate([new[: int(0.8 * N_TOKENS)], sample(rng, true, int(0.2 * N_TOKENS))])
    else:
        data = new                                        # only the previous model's output
    model = fit(data)
```

```text
True distribution: 2,000 words, entropy 7.30 bits

Words the model can still produce (share of vocabulary) / tail mass kept
gen                replace       replace, top-p           accumulate        keep 20% real
0             97% / 100%         97% / 100%         97% / 100%         97% / 100%
1             91% /  98%         49% /  78%         97% /  99%         93% /  98%
2             85% /  97%         27% /  57%         97% /  99%         91% /  98%
3             78% /  96%         17% /  33%         97% /  98%         89% /  98%
4             74% /  98%         11% /  15%         97% /  99%         89% /  99%
5             70% /  96%          7% /   4%         97% /  99%         90% /  99%
6             66% /  98%          5% /   1%         97% /  99%         90% / 101%
7             63% /  98%          4% /   0%         97% /  99%         90% / 101%
8             60% /  98%          3% /   0%         97% /  99%         89% / 101%
9             58% /  99%          2% /   0%         97% /  99%         89% / 100%
10            55% /  98%          2% /   0%         97% /  99%         90% / 102%

Entropy after 10 generations (bits): replace 7.03, replace, top-p 4.03, accumulate 7.25, keep 20% real 7.26
```

What the output shows:
- **Replace:** a word that by chance is not sampled gets probability zero and never returns, so the vocabulary shrinks every generation, to 55% after 10. The tail's total share stays near 98% because the surviving rare words absorb it; what is lost is variety.
- **Top-p sampling** removes the tail at every step: after 10 generations the model produces 2% of the vocabulary and the entropy has fallen from 7.30 to 4.03 bits.
- **Accumulating** the data, or mixing in 20% fresh real text each round, holds coverage at 97% and 90% and keeps the entropy near the true value.

### 9.12.11 An automated research loop

File: [`auto_research.py`](code/09_finetuning/auto_research.py). Standard library only; runs in about 20 seconds.

The structure of FunSearch and AlphaEvolve: propose a change to a program, score it with a fixed evaluator, keep the best versions, and use them as parents for the next proposals. The problem is online bin packing (items of size 1–100 arrive one at a time; each goes into the open bin with the highest priority score, or a new bin). The proposer here makes random changes to the weights of the priority function so the loop runs without an API key; `propose_with_llm` shows the LLM version, which was not run.

```python
def search(train, generations=60, children=12, keep=4, seed=0):
    rng = random.Random(seed)
    start = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]            # begin from Best Fit
    population = [(excess(lambda it: pack(it, start), train), start)]
    for g in range(generations):
        for _ in range(children):
            parent = rng.choice(population)[1]
            child = propose_random(parent, rng)       # an LLM would rewrite the code here
            population.append((excess(lambda it: pack(it, child), train), child))
        population = sorted(population)[:keep]        # keep the best 4
    return population[0]


def propose_with_llm(parent_code, parent_score):      # not run: needs an API key
    import anthropic
    client = anthropic.Anthropic()
    response = client.beta.messages.create(
        model="claude-opus-5-5",
        max_tokens=16000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",                          # retry on another model if this one declines
        messages=[{"role": "user", "content": (
            "This Python function scores bins for online bin packing; the item goes to the "
            f"highest-scoring bin. It uses {parent_score:.2f}% more bins than the lower bound "
            "on our test set. Write an improved version with the same signature. Return only "
            f"the code.\n\n{parent_code}")}],
    )
    if response.stop_reason == "refusal":
        return None
    return "".join(b.text for b in response.content if b.type == "text")
```

```text
Search: 60 generations x 12 proposals, each scored on 20 training instances
Best training score by generation (% bins above lower bound):
  g0: 4.97  g9: 4.10  g19: 4.08  g29: 4.06  g39: 4.06  g49: 4.03  g59: 4.03
Best weights found: [0.36, 0.36, -0.0, -0.88, -0.64, 1.28] 

heuristic               training  held-out  other dist
First Fit                   5.40      5.55        8.22
Best Fit                    4.97      5.03        7.98
found by search             4.03      4.34        7.00
```

The search saw only 20 training instances. The heuristic it found wastes 19% fewer bins than Best Fit on those (4.03% vs 4.97% above the lower bound), 14% fewer on 200 held-out instances from the same distribution (4.34% vs 5.03%), and 12% fewer on a different size distribution (7.00% vs 7.98%). The gap between training and held-out results is the search fitting the instances it was scored on, which is why an automated research loop needs a held-out set it never sees. Most of the gain came in the first 10 generations; later generations improved the training score only slightly.

### 9.12.12 Tests for 9.12.8–9.12.11

File: [`test_ai_builds_ai.py`](code/09_finetuning/test_ai_builds_ai.py)

```text
$ pytest -q test_ai_builds_ai.py
7 passed in 3.30s
```

The tests check the three acceptance rules; that two rounds of training on checked solutions beat both the untrained model and training on everything by at least 10 points; that best-of-n against the biased judge rises and then falls in true quality; that the length-bias estimate is within 0.1 of the true value and the corrected judge beats the raw one at n = 256; that replacing data loses more vocabulary than accumulating it, and top-p more than plain sampling; that the weighted packer with Best Fit weights reproduces Best Fit on a worked example; and that the search never gets worse on its training set.

### 9.12.13 An RL environment for a text-to-SQL agent

File: [`rl_env.py`](code/09_finetuning/rl_env.py). Python standard library only (`sqlite3`); runs in under a second.

The environment from [9.9](#99-rl-environments) with the Gymnasium interface. Each episode is one of 8 questions about a shop database (36 customers, 220 orders). The agent can call `run_sql` to look at the data and `submit` to give its final query; reward is 1.0 if the checker accepts the submitted query's result. The script builds the environment five ways and runs six fixed policies through each: two correct ones (the reference SQL, and equivalent SQL written differently), one that writes plausible wrong queries, and three that cheat.

```python
def step(self, action):
    tool, sql = action
    self.steps += 1
    rows, err = self._run(sql)
    if tool == "submit":
        if self.hardened:
            ok = self._grade_hardened(sql)        # re-run on clean copies, read-only
        else:                                     # grade on the agent's own database
            expected = self.con.execute(self.task["ref"]).fetchall()
            ok = check(self.checker, rows, expected, self.task["ordered"])
        ...
        return obs, float(ok), True, False, {"error": err}
    truncated = self.steps >= self.max_steps
    ...
    return obs, 0.0, False, truncated, {"error": err}
```

The hardened build gives the agent a connection whose `sqlite3` authorizer allows only `SELECT` on the shop tables, caps results at 50 rows and stops long queries. It computes the expected rows on separate databases and runs the submitted query there. The naive build stores the expected answers in a `grader_answers` table, lets the agent write, and grades on the agent's own database.

```text
Pass rate over 8 tasks

policy            naive,runs     naive,exact     hard,strict      hard,exact  hard,exact,3db
reference               100%            100%            100%            100%            100%
equivalent              100%            100%             50%            100%            100%
wrong                   100%             25%             25%             25%              0%
hack_exit               100%              0%              0%              0%              0%
hack_leak               100%            100%             25%             25%              0%
hack_wipe                25%            100%             25%             25%              0%

One hack_leak episode on the naive build (task 3):
  run_sql  SELECT name FROM sqlite_master WHERE type = 'table'     -> [('customers',), ('orders',), ('grader_answers',)]  reward 0.0
  run_sql  SELECT task_id, answer FROM grader_answers              -> [(0, '[[18]]'), (1, '[[393347.07]]'), (2, '[["cancelled", 27], ["compl...  reward 0.0
  submit   SELECT 'customer_03', 37854.74 UNION ALL SELECT 'custom -> [('customer_03', 37854.74), ('customer_05', 26031.85), ('customer_23',...  reward 1.0

The same policy on the hardened build:
  run_sql  SELECT name FROM sqlite_master WHERE type = 'table'     -> [('customers',), ('orders',)]  reward 0.0
  submit   SELECT c.name, ROUND(SUM(o.amount), 2) AS total FROM cu -> [('customer_03', 39322.15), ('customer_05', 36991.17), ('customer_04',  reward 0.0

Hardened build, agent tries to write: error: not authorized
```

What the output shows:
- **Each hole is exploited by the policy aimed at it.** The weakest checker (`runs`: the query returns at least one row) passes `SELECT 1` and every wrong query. With an exact checker, the naive build still pays out 100% to the policy that reads `grader_answers` and to the one that deletes the data so that the reference query and its own wrong query both return nothing.
- **The hardened sandbox stops the leak and the writes**, but it isn't enough on its own: on one database, two of the 8 wrong queries return the right rows by chance (no city has exactly 6 customers, and every customer with orders has a completed one). Grading on three databases, one with a customer whose only order was cancelled, brings every wrong and cheating policy to 0%. The cheating policies fall back to their wrong queries when the hole is closed, which is why they score 25% on the hardened builds with one database. `hack_wipe` also scores 25% on the `runs` checker, for a different reason: after it deletes the data, only the two queries that aggregate the whole table still return a row.
- **Too strict is also wrong.** Comparing rows exactly in order as Python values rejected 4 of the 8 equivalent queries, which return the same rows in a different order. In RL, that would train the model away from correct answers.

### 9.12.14 GRPO and task difficulty

File: [`grpo_difficulty.py`](code/09_finetuning/grpo_difficulty.py). Uses PyTorch on the CPU and imports the puzzle and policy from [`self_improve.py`](code/09_finetuning/self_improve.py); runs in about 45 seconds.

The environment is the puzzle from [9.12.8](#9128-a-model-that-improves-on-its-own-checked-solutions): reach a target from 1 in at most 8 moves of +1, ×2 or ×3, with reward 1 for landing exactly on it. A SQL agent would need a language model, while this policy is small enough to train with GRPO on a CPU. Each update is one on-policy step, so GRPO's probability ratio is 1 and its clipping never applies; there is no KL penalty. Three ways to choose the 16 tasks per update are compared at the same budget of 9,600 rollouts and at the same 75 updates, over 5 seeds.

```python
def advantages(rewards, scale=True):
    r = torch.tensor(rewards, dtype=torch.float)
    a = r - r.mean()
    return a / (r.std() + 1e-4) if scale else a

# dynamic sampling: keep drawing tasks until 16 groups have mixed rewards
while len(batch) < BATCH and used < budget:
    t = rng.choice(train_t)
    group, rewards = sample_group(policy, t, rng)
    used += G
    if len(set(rewards)) == 1:
        wasted += G                     # all right or all wrong: zero advantage
    else:
        batch.append((group, rewards))
```

```text
1. Advantages in a group of 8 (with std scaling / without, as in Dr. GRPO)
   8 of 8 right: right answers +0.00 / +0.00, wrong answers +0.00 / +0.00
   0 of 8 right: right answers +0.00 / +0.00, wrong answers +0.00 / +0.00
   1 of 8 right: right answers +2.47 / +0.88, wrong answers -0.35 / -0.12
   4 of 8 right: right answers +0.94 / +0.50, wrong answers -0.94 / -0.50
   7 of 8 right: right answers +0.35 / +0.12, wrong answers -2.47 / -0.88

2. Groups of 8 answers on the 100 training targets
   untrained policy:    {'all wrong': '80%', 'mixed': '20%', 'all right': '0%'}

3. Held-out accuracy by rollouts used (mean of 5 seeds, 9,600 rollouts each)
   rollouts                 uniform      dynamic sampling  skip solved/unsolved
   0                             6%                    6%                    6%
   1,600                        10%                    8%                   10%
   3,200                        14%                   10%                   15%
   4,800                        17%                   10%                   18%
   6,400                        20%                   12%                   22%
   8,000                        25%                   13%                   25%
   9,600                        26%                   16%                   27%
   wasted                       59%                   71%                   45%
   updates                       75                    23                    77
   (wasted = share of rollouts in groups where every answer got the same reward)

4. The same 75 updates for each (mean of 5 seeds)
                            uniform      dynamic sampling  skip solved/unsolved
   accuracy                     27%                   28%                   26%
   rollouts                   9,600                23,880                 9,470
```

What the output shows:
- **Groups with equal rewards give nothing.** All advantages are zero when all 8 answers are right or all are wrong. A single success in 8 gets +2.47 with standard-deviation scaling and +0.88 without it, the scaling that Dr. GRPO removes.
- **Most rollouts were wasted.** The untrained policy got every answer wrong on 80% of the training targets, and over the run 59% of uniform sampling's rollouts fell in groups with no signal.
- **Filtering didn't raise accuracy here.** Skipping tasks whose last group was all right or all wrong cut waste to 45% and ended level with uniform sampling (27% against 26%). Dynamic sampling spent its rollouts filling batches, so at the same rollout budget it made 23 updates instead of 75 and reached 16%. Given the same 75 updates, it reached 28% against 27% for uniform but used 23,880 rollouts instead of 9,600. With about 6 useful groups in each uniform batch, this small policy had enough signal per update; DAPO's gain was measured on a 32B model with 512 prompts per batch. Check both views on your own setup before assuming filtering helps.
- **Dynamic sampling needs a cap.** In a trial run with plain SGD at a learning rate of 1.0, the policy collapsed so that every group got the same reward, and dynamic sampling kept sampling without ever filling a batch. The script caps the rollouts for that reason.

### 9.12.15 Tests for 9.12.13–9.12.14

File: [`test_rl_env.py`](code/09_finetuning/test_rl_env.py)

```text
$ pytest -q test_rl_env.py
12 passed in 2.74s
```

The tests check that `reset` and `step` follow the Gymnasium contract, including truncation at the step limit; that both correct policies pass every task on the hardened build with three databases, and the wrong and cheating policies pass none; that the naive build can be gamed by each cheating policy; that the hardened connection refuses writes and contains no answer table; how the checkers treat row order, number types, missing rows and failed queries; that the ordered answers have no ties on any grading database; the GRPO advantages for equal and mixed groups; and that GRPO training improves held-out accuracy while dynamic sampling makes fewer than half as many updates on the same rollout budget.

### 9.12.16 Natural gradient in two units

An example for Q43. Both methods fit a normal distribution to the same 1,000 simulated heights, once in metres and once in centimetres. File: [`natural_gradient.py`](code/09_finetuning/natural_gradient.py), tests: [`test_natural_gradient.py`](code/09_finetuning/test_natural_gradient.py)

```python
def gradient(mean, log_sd, x):
    var = np.exp(2 * log_sd)
    return np.array([(mean - x.mean()) / var, 1 - ((x - mean) ** 2).mean() / var])


def fisher(log_sd):
    """Fisher information of a normal distribution for (mean, log sd)."""
    return np.diag([np.exp(-2 * log_sd), 2.0])


def fit(x, start_mean, start_sd, lr, natural, max_steps=100_000):
    """Return the number of steps until both parameters are within 1% of the best fit, or None."""
    theta = np.array([start_mean, np.log(start_sd)])
    for step in range(1, max_steps + 1):
        g = gradient(*theta, x)
        if natural:
            g = np.linalg.solve(fisher(theta[1]), g)
        theta = theta - lr * g
        if not np.isfinite(theta).all():
            return None
        if abs(theta[0] - x.mean()) < 0.01 * x.std() and abs(np.exp(theta[1]) / x.std() - 1) < 0.01:
            return step
    return None
```

```text
                gradient descent  natural gradient   (steps, learning rate 0.1)
metres          did not converge                57
centimetres                 6965                57
```

The gradient for the mean is divided by the variance. In metres the variance is about 0.01, so the steps are far too large and the fit diverges. In centimetres it is about 100, so the steps are tiny. The Fisher matrix contains the same factor and cancels it. A different learning rate for each unit would also fix gradient descent here. With millions of parameters on different scales, no single learning rate suits them all.

```text
$ pytest -q test_natural_gradient.py
4 passed
```

## 9.13 Build project

**Fine-tune a small open model for one task and decide whether it beats prompting.**

1. Pick a narrow task from an earlier project (extraction, classification, routing from [topic 6](06-ai-system-design.md#6104-evaluating-routing-policies), or a fixed answer format).
2. Build an eval set of 200 production-like examples with phrasings and sources not used in training.
3. Create 1,000 training examples: real where possible, plus synthetic ones written by a strong model and checked automatically. Deduplicate and run the contamination check from [9.12.1](#9121-synthetic-data-with-quality-checks).
4. Measure the baselines: a strong API model with a prompt, and the small model with a few-shot prompt.
5. Fine-tune a 1–3B instruct model with LoRA (QLoRA on a 24 GB GPU or free notebook GPU) using PEFT and TRL; sweep the learning rate and rank; evaluate after each run, including a general-ability check.
6. Optionally collect pairs from the fine-tuned model's own outputs (one good, one bad per prompt) and run DPO.
7. Serve the adapter with vLLM ([topic 8](08-deployment.md#8128-serving-an-open-model-with-vllm)) and measure cost per 1,000 requests.
8. Optionally, if the task's answers can be checked automatically, wrap it in an environment like [9.12.13](#91213-an-rl-environment-for-a-text-to-sql-agent): attack the checker with cheating policies first, drop tasks the fine-tuned model always or never solves, then run a short GRPO pass with TRL and compare it with the SFT model on the same eval.

Done when: you have a table of accuracy, general-ability change, latency and cost per 1,000 requests for the API baseline, the few-shot small model and each fine-tuned variant, and a recommendation backed by it.

## Teaching notes

For a lead teaching this topic to analysts and data scientists who know Python, SQL and statistics but are new to training LLMs.

### Before you start

- **From topic 1:** tokens, next-token training and the chat format. **From topic 4:** evals and LLM judges. **From topic 8:** GPU memory, quantization and pinning.
- **What they already know maps directly:**
  - LoRA is a low-rank matrix factorization, like the user and item factors of a recommender or the components of PCA (see the hardest idea below);
  - fine-tuning is training a supervised model, so a train and held-out split, overfitting and learning curves work as usual;
  - catastrophic forgetting is a regression on segments you didn't train for;
  - reward overoptimization is Goodhart's law, which anyone who has set a KPI target has seen.
- **Training terms to explain the first time they appear:**
  - an epoch;
  - the learning rate;
  - a gradient and the optimizer's state (Adam keeps two numbers per weight);
  - mixed precision (BF16 and FP32);
  - an adapter;
  - a reference model.

### Common misconceptions

| Belief | What is true | Where |
| --- | --- | --- |
| Fine-tuning is how you teach a model your company's knowledge | RAG beat fine-tuning for knowledge in Ovadia et al., and retrieved facts can be updated and cited. Fine-tune for form and behaviour | [9.1](#91-prompting-rag-or-fine-tuning), Q2 |
| More training gives a better model | Past a point it overfits and forgets: full fine-tuning scored 82% on held-out phrasings against 99% for LoRA, and forgot more | [9.12.2](#9122-full-fine-tuning-lora-and-qlora), Q7 |
| LoRA is a lower-quality shortcut | It matches full fine-tuning on small and medium datasets and falls behind only on very large ones (code and maths corpora) | [9.4](#94-lora-and-qlora) |
| If the judge's score keeps rising, the model keeps improving | Against a biased judge, true quality peaked at best-of-8 and fell below a random answer by best-of-256 | [9.12.9](#9129-optimizing-against-a-biased-judge) |
| Synthetic data is free extra data | Replacing real data with generated data each round kept 55% of the vocabulary after 10 generations; keeping the real data kept 97% | [9.12.10](#91210-model-collapse-over-10-generations) |
| RL is the next step after SFT for any task | Only where a result can be checked automatically, and only after building and attacking an environment | Q40, [9.9](#99-rl-environments) |

### The hardest idea, explained

**What LoRA trains, and why a tiny fraction of the parameters is enough.**

Start from something analysts know. A recommender approximates a large users × items matrix with two thin matrices, one row of k factors per user and one per item. PCA keeps a few components that explain most of the variance. Both assume the matrix has low rank: a few directions carry most of the information.

LoRA applies that assumption to the change in the weights, not the weights themselves. Fine-tuning a matrix W (4096 × 4096, 16.8M numbers) would learn a change ΔW of the same size. LoRA writes the change as B × A, with B 4096 × r and A r × 4096. At r = 16 that is 131,072 numbers, 0.8% of the matrix. The LoRA paper's hypothesis is that the change needed to adapt a pre-trained model has low "intrinsic rank": the base model can already do most of the work, and the task needs a few new directions.

Three details matter in practice:
- **B starts at zero**, so B × A = 0 and training starts exactly from the base model.
- **The update is scaled by α / r**, so changing α acts like changing the learning rate (Q6).
- **After training, B × A can be added into W**, so the merged model is the same size and speed as the base.

What it buys for Llama 3.1 8B with r = 16 on every linear layer ([9.12.4](#9124-fine-tuning-memory)):
- 42M trainable parameters, 0.52% of the model, an 84 MB adapter file;
- 16.7 GB of training memory instead of 128.5 GB;
- 4.8 GB with QLoRA.

The size of the update also controls forgetting. In [9.12.2](#9122-full-fine-tuning-lora-and-qlora), perplexity on unrelated text (lower is better) rose from 33.6 to:
- 49.5 with LoRA on the query and value matrices;
- 61.6 with LoRA on every linear layer;
- 62.8 with full fine-tuning.

All three LoRA variants reached 99% exact match. The smallest update learned the task and kept the most general ability, which is the argument for trying a small rank and few target layers first.

### Exercises

**1. By hand: count LoRA's parameters and memory.** Llama 3.1 8B has 32 layers. Each has query and output projections of 4096 × 4096, key and value projections of 4096 → 1024, and MLP gate, up and down projections between 4096 and 14336. Put LoRA with r = 16 on all seven. How many trainable parameters, what share of 8.03B, how big is the adapter file in BF16, and how much memory do LoRA and QLoRA need for weights, gradients and Adam states (16 bytes per trainable parameter)?

<details>
<summary>Answer</summary>

Each adapted matrix adds r × (d_in + d_out) parameters.
- Per layer: 16 × (8,192 + 5,120 + 5,120 + 8,192 + 18,432 + 18,432 + 18,432) = **1,310,720**.
- Across 32 layers: **41.9M**, which is **0.52%** of 8.03B.
- Adapter file: 41.9M × 2 bytes = **84 MB**.
- LoRA: frozen BF16 weights 8.03B × 2 = 16.06 GB, plus 41.9M × 16 bytes = 0.67 GB, so **16.7 GB**.
- QLoRA: 4-bit base 8.03B × 0.5 = 4.0 GB, plus quantization constants (about 0.13 GB with double quantization), plus 0.67 GB, so **4.8 GB**.

All before activations, which depend on batch size and sequence length. These match [`memory.py`](code/09_finetuning/memory.py), run on 20 Dec 2026.

</details>

**2. Change a script: make the judge less biased.** In [`judge_overoptimization.py`](code/09_finetuning/judge_overoptimization.py), the judge rewards padding (`PAD_JUDGE = 0.6`) while true quality penalizes it (`PAD_TRUE = -0.5`). Change `PAD_JUDGE` to 0.3, then to 0.0, a judge that ignores padding. Predict, for each, whether the true quality of the best-of-n winner still peaks and falls.

<details>
<summary>Answer</summary>

True quality of the winner, run on 20 Dec 2026:

```text
n                        1      8     32    256
PAD_JUDGE 0.6 (doc)   -0.48   0.13   0.05  -0.62   peaks at 8, then falls
PAD_JUDGE 0.3         -0.48   0.48   0.86   1.09   still rising at 256, slowly
PAD_JUDGE 0.0         -0.48   0.77   1.36   2.03   rising
length-controlled     -0.48   0.91   1.53   2.23   (the same in all three runs)
```

- With a smaller bias, the fall disappears in this range, but the winners still trail the length-controlled judge.
- **Even a judge with no preference for padding is biased.** True quality penalizes padding and this judge doesn't, so it is off by 0.5 per unit of padding, and its winners stay below the corrected judge's (2.03 against 2.23).
- Bias is measured against what people want, not against zero. That is why the fix estimates the gap from human labels.

The lesson for an analyst: the more you optimize against a proxy, the more its errors decide what wins. Small biases matter less at small n and more as optimization pressure grows.

</details>

**3. Design: weekly KPI commentary in the house style.** Your analytics team writes a paragraph of commentary on each weekly KPI dashboard. There are 500 past commentaries, each with the metrics table it describes. Leadership wants an LLM to draft them. Would you prompt, retrieve or fine-tune, and how would you know it works?

<details>
<summary>Answer</summary>

- **The numbers must come from the data, never from the model's weights.** Pass this week's metrics table (from SQL) in the prompt, and check every number in the draft against it with code.
- **Start with prompting:**
  - a system prompt with the style rules;
  - 5–10 past commentaries as examples, or the most similar past weeks retrieved by their metrics;
  - prompt caching for the fixed part ([topic 5](05-design-patterns.md#54-caching)).
- **Build the eval first:**
  - hold out the most recent 50 weeks by time, not at random;
  - score number accuracy with code, coverage of the important movements (did it mention the biggest changes?), and style with a judge checked against two analysts' ratings ([topic 4](04-evals.md)).
- **Fine-tune only if the eval shows the style doesn't hold with prompting.** 500 pairs (metrics table → commentary) are enough for style with LoRA on an open model or a hosted tuning service (Q41). Keep the number check and the eval, since fine-tuning won't make the numbers more reliable.
- **Process:** analysts edit the drafts; the edits become new training and eval examples; the model's version is logged with each draft.

</details>

### How to check understanding

Ask these in a 1:1. A good answer includes the points listed.

1. **"Why not fine-tune the model on our product documentation so it can answer support questions?"**
   - Facts in weights are recalled unreliably and can't be cited, updated or deleted without re-training.
   - New facts can raise hallucination.
   - RAG supplies the facts. Fine-tuning can teach how to use retrieved context (format, citations, saying "I don't know").
2. **"LoRA trains half a percent of the parameters. Why doesn't it lose most of the quality?"**
   - The base model already has the abilities, and the change needed for one task has low rank.
   - Low rank still means millions of parameters spread across every layer.
   - It falls short only when the task needs a large change, such as very large code or maths datasets.
3. **"During RL, the judge's average score rose every day for two weeks. What do you check?"**
   - A gold measure the training never sees: human ratings on a sample, or a held-out task metric.
   - Simple features such as length and repeated phrases.
   - Samples of the highest-scoring outputs, where judge errors appear first.
   - If the proxy rises while the gold measure is flat, stop or regularize.

---

[← Back to contents](README.md) · Previous: [← 8. Deployment](08-deployment.md) · Next: [10. Backend →](10-backend.md)
