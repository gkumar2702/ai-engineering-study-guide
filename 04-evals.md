# 4. Evals

An eval is a repeatable test of an LLM system: fixed inputs, a way to grade the outputs, and a score you track across versions. Interviewers test whether you can build evals from real failures instead of generic metrics, grade outputs with code, LLM judges and people, check that an LLM judge agrees with human labels before you rely on it, read eval results with the right statistics, and run evals in CI and production.

**[Study guide for this topic](study-guides/04-evals.md)** · [← Back to contents](README.md) · Previous: [← 3. AI agents, memory and MCP](03-ai-agents-memory-and-mcp.md) · Next: [5. Seven design patterns →](05-design-patterns.md)

## Contents

- [4.1 The eval loop](#41-the-eval-loop)
- [4.2 Graders and types of evals](#42-graders-and-types-of-evals)
- [4.3 Key concepts](#43-key-concepts)
- [4.4 Core formulas](#44-core-formulas)
- [4.5 RAG and agent metrics](#45-rag-and-agent-metrics)
- [4.6 Read and watch](#46-read-and-watch)
  - [Videos](#videos)
  - [MOOCs (full online courses)](#moocs-full-online-courses)
  - [Courses, repositories and interactive tools](#courses-repositories-and-interactive-tools)
  - [Practice questions online](#practice-questions-online)
- [4.7 Interview Q&A](#47-interview-qa)
  - [Foundations](#foundations) (Q1–Q6)
  - [LLM as a judge](#llm-as-a-judge) (Q7–Q12)
  - [RAG, agent and conversation evals](#rag-agent-and-conversation-evals) (Q13–Q17)
  - [Test data and statistics](#test-data-and-statistics) (Q18–Q20)
  - [Evals in production](#evals-in-production) (Q21–Q25)
  - [Sample size and structured outputs](#sample-size-and-structured-outputs) (Q26–Q27)
  - [Learning from logs](#learning-from-logs) (Q28)
- [4.8 Code](#48-code)
- [4.9 Build project](#49-build-project)
- [Teaching notes](#teaching-notes)

---

## 4.1 The eval loop

```mermaid
flowchart TD
    T[Collect traces:<br/>real traffic or synthetic inputs] --> E[Error analysis:<br/>read traces, note what went wrong]
    E --> F[Failure taxonomy:<br/>group notes, count each type]
    F --> G[Build graders per failure type:<br/>code checks first, LLM judge if needed]
    G --> V[Validate LLM judges<br/>against human labels]
    V --> C[Change prompt, model,<br/>retrieval or tools]
    C --> R[Run the eval suite:<br/>compare with baseline, CI gate]
    R -->|regression| C
    R -->|better| S[Ship]
    S --> M[Monitor online:<br/>sampled judges, feedback, A/B tests]
    M --> T
```

1. **Look at data first.** Read 50 to 100 traces (inputs, outputs, tool calls) and write a short note on each failure. Hamel Husain and Shreya Shankar call this open coding, and they recommend continuing until new traces stop showing new kinds of failure.
2. **Group the notes** into failure types and count them (axial coding). The counts tell you which evals to build first.
3. **Build one grader per failure type.** Use a code check when the failure can be detected with code (format, a forbidden phrase, a wrong tool, a missing citation). Use an LLM judge for the rest, one judge per failure type, with a binary pass/fail verdict.
4. **Validate each judge** on human-labelled examples before trusting its numbers ([Q9](#llm-as-a-judge)).
5. **Run the suite on every change** and compare with the baseline. Fixed failures go into a regression set that must keep passing.
6. **Keep sampling production traffic.** New failure types appear after launch.

## 4.2 Graders and types of evals

Anthropic's [Demystifying evals for AI agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents) uses these terms: a **task** is one test case with inputs and success criteria; a **trial** is one attempt at a task; a **grader** scores some aspect of a trial; the **transcript** is the full record of a trial; the **outcome** is the final state of the environment. Its example: a booking agent that says "your flight has been booked" passes only if a reservation exists in the database.

| Grader | Examples | Strengths | Weaknesses |
| --- | --- | --- | --- |
| Code-based | Exact or regex match, JSON schema validation, unit tests on generated code, checking database state, checking which tools were called | Fast, cheap, deterministic, easy to debug | Rejects valid variations; can't judge tone or open-ended quality |
| Model-based (LLM judge) | Rubric scoring, pairwise comparison, checking an answer against a reference or the retrieved context | Handles open-ended output; scales | Costs money; varies between runs; has biases; must be checked against human labels |
| Human | Domain-expert review, spot checks, A/B tests with users | Closest to what users and experts want; produces the labels that judges are checked against | Slow, expensive, experts are scarce |

Anthropic's advice: "deterministic graders where possible, LLM graders where necessary or for additional flexibility, and using human graders judiciously for additional validation."

| Type of eval | Question it answers | Expected pass rate |
| --- | --- | --- |
| Capability eval | What can the system do well? | Starts low, so there is room to improve |
| Regression eval | Does it still do everything it used to? | Near 100%; any drop blocks the release |
| Offline eval | How does a new version score on a fixed test set? | Run before release, in CI |
| Online eval | How does the live system perform on real traffic? | Sampled judges, user feedback, A/B tests |

## 4.3 Key concepts

| Concept | What it is | What interviewers check |
| --- | --- | --- |
| Eval vs benchmark | An eval tests your system on your tasks; a benchmark (MMLU, SWE-bench) compares models on a public task set | Why public benchmark scores don't predict how your product performs |
| Task, trial, grader, transcript, outcome | The parts of an eval run ([4.2](#42-graders-and-types-of-evals)) | Grading the outcome (database state) rather than what the agent says it did |
| Golden dataset | A versioned set of inputs with expected outputs or labels, covering normal, edge and adversarial cases | Where the cases come from, coverage, size, how it is kept up to date |
| Error analysis | Reading traces, noting failures (open coding), grouping them into types and counting them (axial coding) | That you look at data before choosing metrics |
| Failure taxonomy | The list of failure types with counts, from error analysis | Which evals to build first |
| Code-based grader | Assertions in code: schema, regex, unit tests, state checks, tool-call checks | First choice when the check can be written in code |
| LLM as a judge | An LLM grades outputs against a rubric, a reference answer or the context | Prompt design, validation, cost |
| Judge biases | Position (prefers the first or second answer), verbosity (prefers longer), self-enhancement (prefers answers it generated itself), weak at checking maths and reasoning | Mitigations: swap order, rubric, reference answer, a different model family |
| Rubric | Written criteria for pass and fail, with examples | Specific to one failure type; examples of both verdicts |
| Binary vs Likert | Pass/fail vs a 1–5 score | Binary forces a decision and is easier to act on and to validate |
| Pointwise vs pairwise | Grade one output alone vs choose the better of two | Pairwise for comparing versions; pointwise for absolute quality and monitoring |
| Reference-based vs reference-free | Compare with an expected answer vs grade against the question and context alone | Reference-free scales to production traffic, where there is no expected answer |
| Judge validation | Measuring judge verdicts against human labels: TPR, TNR, Cohen's kappa | Why raw agreement misleads when failures are rare |
| Inter-annotator agreement | How often two human labellers agree (Cohen's kappa) | If humans disagree, the rubric is unclear and no judge can do better |
| Faithfulness (groundedness) | Share of claims in an answer that the retrieved context supports | Separate from correctness: an answer can be faithful to a wrong document |
| Answer relevance | Whether the answer addresses the question | Complete but off-topic answers |
| Context precision and recall | Whether the retrieved chunks are relevant and ranked high, and whether they cover the reference answer | Diagnosing retrieval vs generation failures (topic 2) |
| Tool-call accuracy | Right tool, right arguments, at a single step | Component-level agent eval |
| Trajectory vs outcome eval | Grading the path the agent took vs the end state | Grade outcomes, plus rules for unsafe steps; don't require one fixed path |
| pass@k and pass^k | At least one of k trials succeeds vs all k succeed | pass^k measures reliability for customer-facing agents |
| Statistical significance | Confidence intervals, paired comparisons, enough cases to detect the change you care about | Whether a 3-point gain is real ([4.4](#44-core-formulas)) |
| Regression tests in CI | Evals that run on every change and block a merge below a threshold | Fast code checks on each PR, full suite nightly or before release |
| Prompt and model versioning | Prompts, model ids and parameters stored and versioned with the code, linked to eval results | Reproducing any past result; rolling back |
| Counterfactual (off-policy) evaluation | Estimating from the old policy's logs what a new policy would have scored, by reweighting logged outcomes (IPS). A different idea from the counterfactual explanations in [topic 12](12-interpretability.md#123-explaining-tabular-models), which ask what change to one input would flip one decision | Logged probabilities, overlap between the policies, variance; when an A/B test is still needed (Q28) |
| Online evals and monitoring | Judges run on sampled production traces, user feedback, A/B tests, alerts on drops | Offline sets miss new failure types |
| Cost and latency evals | Tokens, cost per successful task, time to first token, p50 and p95 latency | A better prompt that doubles cost may not be worth it |
| Red-team and safety evals | Adversarial inputs: jailbreaks, prompt injection, harmful requests, data leaks | Attack success rate; topic 7 |
| Synthetic test data | LLM-generated inputs built from dimensions (feature, persona, scenario) | Making it realistic; real data first |
| Saturation and contamination | Scores near 100% stop showing progress; test items that leaked into training data inflate scores | Refreshing the set; private held-out data |

## 4.4 Core formulas

Pass rate p over n tasks, with standard error and a 95% confidence interval. The interval shrinks with the square root of n: four times the tasks halve its width.

```math
\mathrm{SE} = \sqrt{\frac{p(1-p)}{n}}, \qquad \text{95\% CI} = p \pm 1.96\,\mathrm{SE}
```

Two versions A and B on the same n tasks: work on the per-task differences. Shared task difficulty cancels, so the paired interval is narrower than comparing two separate intervals ([Miller, 2024](https://arxiv.org/abs/2411.00640)).

```math
d_i = b_i - a_i, \qquad \bar d \pm 1.96\,\frac{s_d}{\sqrt n}
```

McNemar test for paired pass/fail: only tasks where A and B disagree count. Under "no difference", the number fixed by B out of the disagreeing tasks follows Binomial(fixed + broken, 0.5).

pass@k and pass^k from n trials with c successes, without replacement ([Chen et al., 2021](https://arxiv.org/abs/2107.03374); [τ-bench](https://arxiv.org/abs/2406.12045)). With a per-trial success rate p they are close to 1 − (1 − p)^k and p^k.

```math
\text{pass@}k = 1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}, \qquad \text{pass}^k = \frac{\binom{c}{k}}{\binom{n}{k}}
```

Judge validation with PASS as the positive class: TPR is the share of human-PASS cases the judge passes, TNR the share of human-FAIL cases it fails. Cohen's kappa corrects agreement p_o for the agreement p_e expected by chance.

```math
\mathrm{TPR} = \frac{TP}{TP + FN}, \qquad \mathrm{TNR} = \frac{TN}{TN + FP}, \qquad \kappa = \frac{p_o - p_e}{1 - p_e}
```

Correcting a judge's observed pass rate with its measured TPR and TNR. The judge passes true passes with probability TPR and true failures with probability 1 − TNR; solving for the true rate θ:

```math
p_{\text{obs}} = \mathrm{TPR}\,\theta + (1 - \mathrm{TNR})(1 - \theta) \;\Rightarrow\; \theta = \frac{p_{\text{obs}} + \mathrm{TNR} - 1}{\mathrm{TPR} + \mathrm{TNR} - 1}
```

RAG answer metrics as defined in [Ragas](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/):

```math
\text{Faithfulness} = \frac{\text{claims in the answer supported by the context}}{\text{claims in the answer}}, \qquad \text{Context recall} = \frac{\text{claims in the reference supported by the context}}{\text{claims in the reference}}
```

## 4.5 RAG and agent metrics

| System | Metric | Measures | Needs a reference? | Grader |
| --- | --- | --- | --- | --- |
| RAG retrieval | Recall@K, MRR, nDCG ([topic 2](02-rag-and-retrieval-metrics.md#23-core-formulas)) | Did the right chunks come back, and how high? | Labelled relevant chunks | Code |
| RAG retrieval | Context precision | Are the retrieved chunks relevant, with relevant ones ranked first? | Optional | LLM or code |
| RAG retrieval | Context recall | Do the chunks contain everything in the reference answer? | Reference answer | LLM |
| RAG generation | Faithfulness | Is every claim supported by the retrieved context? | No | LLM, or an NLI model |
| RAG generation | Answer relevance | Does the answer address the question? Ragas generates questions from the answer and compares their embeddings with the original question | No | LLM + embeddings |
| RAG generation | Answer correctness | Does the answer match the reference? | Reference answer | LLM or code |
| RAG generation | Citation accuracy | Does each cited chunk support the sentence that cites it? | No | LLM or code |
| Agent | Task success (outcome) | Is the end state right: refund issued, tests pass, booking exists? | Expected end state | Code |
| Agent | Tool-call accuracy | Right tool and arguments at a given step | Expected call | Code |
| Agent | Trajectory rules | No unsafe or forbidden steps (refund without a lookup, deleting files) | Rules | Code or LLM |
| Agent | pass^k | Does it succeed in all k trials? | Expected end state | Code |
| Agent | Steps, tokens, cost per successful task | Efficiency | No | Code |
| Any | Latency (TTFT, p50, p95) | Speed users see | No | Code |

## 4.6 Read and watch

| Source | What you get from it |
| --- | --- |
| [Anthropic: Demystifying evals for AI agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents) | Published 9 Jan 2026. Terms, grader types, capability vs regression evals, pass@k vs pass^k, and a roadmap in nine steps (Step 0 to Step 8) |
| [Hamel Husain: Your AI product needs evals](https://hamel.dev/blog/posts/evals/) | Why evals drive product progress; unit tests, human and model evals, a worked example |
| [Hamel Husain: Creating an LLM-as-a-judge that drives business results](https://hamel.dev/blog/posts/llm-judge/) | Domain expert, binary verdicts with critiques, iterating a judge until it agrees with the expert |
| [Hamel Husain and Shreya Shankar: LLM evals FAQ](https://hamel.dev/blog/posts/evals-faq/) | Error analysis, open and axial coding, judge validation with TPR and TNR, synthetic data, CI |
| [Hamel Husain: A field guide to rapidly improving AI products](https://hamel.dev/blog/posts/field-guide/) | Looking at data, custom annotation tools, experiment-driven roadmaps |
| [Eugene Yan: Task-specific LLM evals that do and don't work](https://eugeneyan.com/writing/evals/) | Evals for classification, summarization, translation, toxicity and copyright |
| [Eugene Yan: Evaluating the effectiveness of LLM-evaluators](https://eugeneyan.com/writing/llm-evaluators/) | Survey of LLM-judge research: pointwise vs pairwise, biases, what works |
| [What we learned from a year of building with LLMs](https://applied-llms.org/) | Practitioner lessons, including assertion-based tests and LLM judges |
| [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685) | GPT-4 judges reach over 80% agreement with humans, the level humans reach with each other; position, verbosity and self-enhancement bias |
| [Large Language Models are not Fair Evaluators](https://arxiv.org/abs/2305.17926) | Position bias: changing answer order let Vicuna-13B beat ChatGPT on 66 of 80 queries; three fixes: multiple evidence calibration, balanced position calibration and human-in-the-loop calibration |
| [G-Eval](https://arxiv.org/abs/2303.16634) | LLM judging with chain-of-thought and a form; Spearman 0.514 with humans on summarization |
| [Who Validates the Validators?](https://arxiv.org/abs/2404.12272) (Shankar et al.) | Aligning LLM graders with human grades; "criteria drift": grading outputs changes the criteria |
| [Adding Error Bars to Evals](https://arxiv.org/abs/2411.00640) and [Anthropic's summary](https://www.anthropic.com/research/statistical-approach-to-model-evals) | Standard errors, clustered errors, paired comparisons and power analysis for evals |
| [Codex paper](https://arxiv.org/abs/2107.03374) and [τ-bench](https://arxiv.org/abs/2406.12045) | The unbiased pass@k estimator; pass^k for agent reliability |
| [Eugene Yan: Counterfactual evaluation for recommendation systems](https://eugeneyan.com/writing/counterfactual-evaluation) | Published Apr 2022. Why logged data misleads when the system chose what users saw; IPS, clipped IPS and self-normalised IPS, and what goes wrong with each |
| [Ragas paper](https://arxiv.org/abs/2309.15217) and [Ragas metrics](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/) | Faithfulness, answer relevance, context precision and recall |
| [Chatbot Arena paper](https://arxiv.org/abs/2403.04132) | Pairwise human votes turned into model rankings with a Bradley-Terry model |
| [Red Teaming Language Models with Language Models](https://arxiv.org/abs/2202.03286) | Using one LLM to generate test cases that make another fail |
| [Claude docs: Define success criteria and build evaluations](https://platform.claude.com/docs/en/test-and-evaluate/develop-tests) | Measurable criteria; code, human and LLM grading with examples |
| Tools: [promptfoo](https://www.promptfoo.dev/docs/intro/), [Inspect](https://inspect.aisi.org.uk/), [DeepEval](https://deepeval.com/docs/getting-started), [LangSmith evaluation](https://docs.langchain.com/langsmith/evaluation-concepts), [OpenAI Evals](https://github.com/openai/evals) | Eval frameworks: config-driven tests, agent evals, pytest-style LLM tests, tracing with datasets |
| [pytest: parametrizing tests](https://docs.pytest.org/en/stable/how-to/parametrize.html) | One test per eval case, used in [4.8.3](#483-a-regression-gate-in-pytest) |

Everything below is free to use. Lengths and upload dates come from YouTube; repositories were checked on GitHub (stars, last update, not archived) on 20 Dec 2026.

### Videos

| Video | Length | What it covers |
| --- | --- | --- |
| [Hamel Husain: AI eval concepts explained in 15 minutes](https://www.youtube.com/watch?v=3rlYBCDK0K4) (2026) | 14 min | Product evals versus model benchmarks, traces, error analysis, automated evals and common mistakes. Watch this first. |
| [Hamel Husain: Error analysis](https://www.youtube.com/watch?v=e2i6JbU2R-s) (2025) | 12 min | How to read traces and group failures before writing any eval ([4.1](#41-the-eval-loop)) |
| [Hamel Husain and Shreya Shankar: LLM evals, common mistakes](https://www.youtube.com/watch?v=GL0XhAj5LPE) (2025) | 28 min | Why public benchmarks are not application evals, why generic metrics fail, and why domain experts should do the labelling |
| [IBM Technology: LLM as a judge](https://www.youtube.com/watch?v=trfUBIDeI1Y) (2025) | 6 min | Direct assessment versus pairwise comparison, and the biases a judge model has ([4.2](#42-graders-and-types-of-evals)) |
| [IBM Technology: What are LLM benchmarks?](https://www.youtube.com/watch?v=kDY4TodQwbg) (2024) | 6 min | What public benchmarks measure and how to use them to shortlist models |
| [Dave Ebbelaar: How to systematically set up LLM evals](https://www.youtube.com/watch?v=a3SMraZWNNs) (2025) | 55 min | Metrics, unit tests and LLM-as-a-judge set up in code for an agent application |
| [Lenny's Podcast: Why AI evals are the hottest new skill for product builders](https://www.youtube.com/watch?v=BsWxPI9UM4c) (Hamel Husain and Shreya Shankar, 2025) | 1 h 47 min | A long walk through real examples: error analysis first, how many evals you need, and when to use a judge |
| [Stanford CS336, Spring 2026: Lecture 12, Evaluation](https://www.youtube.com/watch?v=JpAxdTWQJxM) | 1 h 19 min | The evaluation lecture from Stanford's language modelling course (Percy Liang and Tatsunori Hashimoto) |

### MOOCs (full online courses)

Full courses with a syllabus and a sequence of lectures, from universities and course platforms. The lectures and materials are free unless the row says otherwise. Checked on 20 Dec 2026.

| Course | Format and cost | What it covers |
| --- | --- | --- |
| [Kaggle and Google: 5-Day AI Evaluation Intensive](https://www.kaggle.com/competitions/5-day-ai-evaluation-intensive-course-with-google/overview) | Free; runs live 25–29 January 2027 and registration is open ([announcement](https://blog.google/innovation-and-ai/technology/developers-tools/kaggle-ai-evaluation-intensive-course-january-2027/)). Earlier Kaggle intensives stayed online as self-paced guides afterwards | Testing whether an AI agent works after you ship it. The newest course on this list |
| [DataTalksClub: LLM Zoomcamp](https://github.com/DataTalksClub/llm-zoomcamp): [evaluation](https://github.com/DataTalksClub/llm-zoomcamp/tree/main/04-evaluation) and [monitoring](https://github.com/DataTalksClub/llm-zoomcamp/tree/main/05-monitoring) modules | Free: pre-recorded videos, homework and a project. Self-paced at any time; the certificate needs a [live cohort](https://datatalks.club/courses/llm-zoomcamp/2026) | Evaluating retrieval and answers for a RAG application, then monitoring it with user feedback and dashboards |
| [Evidently AI: LLM evaluation for AI builders, applied course](https://www.evidentlyai.com/llm-evaluation-course-practice) | Free with sign-up; video lessons and 10 code tutorials | Custom LLM judges, RAG evaluation and adversarial testing in code ([4.2](#42-graders-and-types-of-evals)) |
| [Berkeley: Agentic AI MOOC, Fall 2025](https://agenticai-learning.org/f25) ([YouTube playlist](https://www.youtube.com/playlist?list=PLS01nW3RtgoqGkm4UeqNeZLccW-OGc1fJ)): the evaluation lectures | Free recordings | "Agent Evaluation & Project Overview" (6 Oct 2025); Sida Wang (Meta), "Predictable Noise in LLM" (27 Oct), on noise in LLM evals, with *Adding Error Bars to Evals* as the reading; and Clay Bavor (Sierra) on deploying real-world agents (10 Nov), with τ²-bench as the reading on evaluating conversational agents |
| [Kaggle and Google: 5-Day AI Agents Intensive](https://www.kaggle.com/learn-guide/5-day-agents): day 4 | Free and self-paced; needs a Kaggle account. Whitepapers, codelabs and livestream recordings | The agent quality day: evaluating and observing agents |

### Courses, repositories and interactive tools

| Resource | What you get from it |
| --- | --- |
| [DeepLearning.AI: Evaluating AI Agents](https://www.deeplearning.ai/short-courses/evaluating-ai-agents/) and [Automated Testing for LLMOps](https://www.deeplearning.ai/short-courses/automated-testing-llmops/) | Short courses, free to enrol (the certificate needs a paid plan): structured evaluation of an agent, and a CI pipeline that runs evals on every change ([4.8.3](#483-a-regression-gate-in-pytest)) |
| [LangChain Academy: Improving Agents with Evals](https://academy.langchain.com/courses/building-reliable-agents) | Free course from LangChain, 23 lessons (the course page is headed "Agent Evals"): take an agent from first run to production with a loop of continuous improvement in LangSmith; offline vs online evals and monitoring agents in production ([4.1](#41-the-eval-loop)) |
| [Hugging Face: LLM evaluation guidebook](https://github.com/huggingface/evaluation-guidebook) | Practical and theoretical notes on LLM evaluation from the Hugging Face team: automatic benchmarks, human evaluation, model judges, troubleshooting |
| [Claude Cookbooks: Building evals](https://github.com/anthropics/claude-cookbooks/blob/main/misc/building_evals.ipynb) | A notebook with the parts of an eval and code-based, human and model-based grading |
| [Eugene Yan: An LLM-as-judge won't save the product; fixing your process will](https://eugeneyan.com/writing/eval-process/) | Product evals as the scientific method: look at the data, form a hypothesis, run an experiment, then monitor. The process matters more than the judge model. |
| [EleutherAI/lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) and [stanford-crfm/helm](https://github.com/stanford-crfm/helm) | The two common frameworks for running public benchmarks on models. Use them to compare base models, not to test your application |

### Practice questions online

Answer each question out loud before reading the answer, then compare it with [4.7](#47-interview-qa).

| Source | Questions for this topic | Answers |
| --- | --- | --- |
| [AI Engineer Interview Questions: evaluation and observability](https://github.com/ombharatiya/AI-Engineer-Interview-Questions/tree/main/07-evaluation-and-observability) | A crash course followed by 63 questions: grader types, LLM-as-judge, pass@k, logging, reference-free metrics | In the repository |
| [AI Engineering Interview Questions (Amit Shekhar): evaluation and testing](https://github.com/amitshekhariitbhu/ai-engineering-interview-questions#evaluation-and-testing) | 36 questions | 15 of the 36 link to an answer on the author's blog or YouTube channel; the other 21 have no answer |
| [Awesome Generative AI Guide: 62 common GenAI questions](https://github.com/aishwaryanr/awesome-generative-ai-guide/blob/main/interview_prep/60_gen_ai_questions.md) | The "Training, inference and evaluation" section (7 questions) | In the file |
| [LLMInterviewQuestions: evaluation of LLM systems](https://github.com/llmgenai/LLMInterviewQuestions#evaluation-of-llm-system) and [hallucination control](https://github.com/llmgenai/LLMInterviewQuestions#hallucination-control-techniques) | Question lists collected from interviews | Questions only; the answers are in a paid course |

## 4.7 Interview Q&A

Answer each question out loud before opening it.

### Foundations

<details>
<summary><b>Q1. Why are LLM applications hard to test, and what is an eval?</b></summary>

Outputs are open-ended, many different answers can be correct, the same input can give different outputs on different runs, and a change to a prompt or model can fix one case and break another you never looked at. Unit tests with exact expected strings don't cover this. An eval is a fixed set of inputs, one or more graders that score each output (code checks, an LLM judge, or people), and an aggregate score tracked across versions. It turns "the new prompt feels better" into "the new prompt passes 84% vs 79% on the same 300 cases, and the difference is outside the noise".

</details>

<details>
<summary><b>Q2. You're starting a new LLM feature with no eval data. Where do you begin?</b></summary>

1. Get inputs: real traffic from a beta or internal users if possible; otherwise write synthetic inputs that cover the main features, user types and scenarios ([Q19](#test-data-and-statistics)).
2. Run the system and read 50 to 100 traces, writing a note on each failure.
3. Group the notes into failure types and count them.
4. Write evals for the most frequent and most costly types: code checks first, an LLM judge where code can't decide.
5. Start small. Anthropic suggests 20 to 50 tasks drawn from real failures; early on, the changes you make are large enough that a small set detects them.

Add cases from bug reports and support tickets as they arrive. Don't start from generic metrics such as "helpfulness": they rarely match the failures your product has.

</details>

<details>
<summary><b>Q3. What is error analysis, and why do it before choosing metrics?</b></summary>

Error analysis is reading traces and recording what went wrong. Open coding: write a free-text note on each bad trace ("cited a refund policy that doesn't exist", "asked for the order id twice"). Axial coding: group the notes into categories and count them. Stop when new traces stop revealing new categories (theoretical saturation); Husain and Shankar suggest about 100 traces. One domain expert should make the pass/fail calls, so the standard stays consistent. The output is a ranked list of failure types, which tells you which graders to build. Without it, teams measure generic qualities that don't match how their product fails, and the scores move without the product getting better.

</details>

<details>
<summary><b>Q4. How do you build a golden dataset?</b></summary>

- **Sources:** production logs (sampled across segments), bug reports, support tickets, domain-expert cases, and synthetic cases for gaps.
- **Coverage:** every main feature and user type, edge cases (empty input, very long input, other languages), and adversarial cases (prompt injection, out-of-scope requests). Include cases where the system should not act, such as questions it should refuse or not use a tool for; Anthropic calls this a balanced problem set.
- **Labels:** the expected output, expected end state or relevant chunks, written by domain experts; two experts should agree on each label.
- **Size:** enough to detect the change you care about. With 100 cases, a 95% confidence interval on an 80% pass rate is about ±8 points.
- **Maintenance:** version it with the code, add every fixed bug as a regression case, retire cases that no longer reflect the product, and keep a held-out part that is never used to tune prompts.

</details>

<details>
<summary><b>Q5. Code-based graders, LLM judges or human review: when do you use each?</b></summary>

Code-based when the criterion can be checked in code: valid JSON, required fields, a regex for a phone number, the SQL runs and returns the right rows, the unit tests pass, the right tool was called, the refund exists in the database. They are fast, free and deterministic, so they can run on every commit. LLM judges when the criterion needs reading comprehension: is every claim supported by the context, did the reply follow the tone guide, did it answer the question. Validate them against human labels first. Human review to define the criteria, label data for judge validation, check high-stakes outputs, and spot-check production. A typical suite is mostly code checks, a few LLM judges for specific failure types, and a small amount of human labelling to measure how well the judges agree with people.

</details>

<details>
<summary><b>Q6. Capability vs regression evals, and offline vs online evals: what is the difference?</b></summary>

A capability eval measures what the system can do and should start with a low pass rate, so there is room to improve; it guides development. A regression eval holds cases the system already handles and should stay near 100%; any drop blocks a release. Cases graduate from capability to regression once they pass reliably. Offline evals run on a fixed dataset before release, in CI or on demand. Online evals measure the live system: LLM judges on a sample of production traces, user signals (thumbs down, edits, retries, escalations), and A/B tests on business metrics. Offline evals catch regressions before users see them; online evals find failure types the offline set doesn't contain yet.

</details>

### LLM as a judge

<details>
<summary><b>Q7. How do you design an LLM-as-a-judge prompt?</b></summary>

- One judge per failure type ("unsupported claim", "wrong tone"), not one judge scoring everything.
- A binary verdict, PASS or FAIL, with the definition of each written out.
- The critique before the verdict, so the verdict follows from the reasoning.
- Few-shot examples of both verdicts, taken from labelled data, including borderline cases.
- Give the judge what it needs: the context for faithfulness, a reference answer for correctness.
- Structured output (a schema with `critique` and `verdict`) so parsing never fails.
- Where possible, use a model from a different family than the one being judged, which reduces self-enhancement bias.

The prompt in [4.8.2](#482-an-llm-judge-validated-against-human-labels) follows this pattern. Then validate it ([Q9](#llm-as-a-judge)).

</details>

<details>
<summary><b>Q8. What biases do LLM judges have, and how do you reduce them?</b></summary>

From the MT-Bench paper and later work:

- **Position bias:** in pairwise comparisons, judges prefer the answer in one position. Changing the order let Vicuna-13B beat ChatGPT on 66 of 80 queries with ChatGPT as the judge. Fix: run both orders and count a win only when both agree.
- **Verbosity bias:** judges prefer longer answers. Fix: a rubric that says length is not quality, reference answers, and comparing answers of similar length. Swapping order does not fix it; [4.8.2](#482-an-llm-judge-validated-against-human-labels) shows a longer wrong answer winning in both orders.
- **Self-enhancement:** judges favour answers they generated themselves. Fix: judge with a different model, ideally from another family, or use several judges.
- **Weak at maths and multi-step reasoning:** a judge can approve a wrong calculation. Fix: give it the reference answer, or check with code.
- **Leniency:** judges pass too much. Fix: measure TNR on labelled failures.

</details>

<details>
<summary><b>Q9. How do you know your LLM judge can be trusted?</b></summary>

Compare it with human labels. Have a domain expert label 100 to 200 outputs per failure type, with both passes and failures represented. Split the labels: a few examples go into the prompt as few-shot examples, a dev set for improving the prompt, and a test set you use once after the prompt is frozen. Report TPR (how many human passes the judge passes) and TNR (how many human failures it catches) separately. Raw agreement misleads: if 5% of outputs fail, a judge that always says PASS agrees 95% of the time and catches nothing. Cohen's kappa summarizes agreement beyond chance. Re-check the judge when the prompt, the judge model or the product changes. If the judge reports a confidence you have validated, you can accept its confident verdicts and send the rest to a stronger judge: [JEV-as-a-Judge](https://arxiv.org/abs/2609.26550) (Sep 2026) did this with a threshold fixed in advance and was 0.9 points more accurate than GPT-6 alone on 1,610 held-out pairs, at 41% of its fee. The cheap judge was weaker on maths, code and logic, so check the threshold on your own labels. In [4.8.2](#482-an-llm-judge-validated-against-human-labels) a code-based stand-in reaches only TPR 0.67 and TNR 0.57, kappa 0.24, so it is not fit to use.

</details>

<details>
<summary><b>Q10. Why binary pass/fail instead of a 1–5 score?</b></summary>

A pass/fail verdict forces a decision on a clear criterion, and the result is easy to act on: 12% of answers contain an unsupported claim. With a 1–5 scale, labellers and judges disagree about what separates a 3 from a 4, scores cluster in the middle, and nobody knows what to do about an average of 3.6. Binary labels are also easier to validate (TPR and TNR) and to compute confidence intervals for. If you need gradations, use several binary checks (supported claims, follows format, answers the question) rather than one scale.

</details>

<details>
<summary><b>Q11. Pointwise or pairwise judging: when do you use each?</b></summary>

Pairwise (which of these two answers is better?) is more reliable for subjective qualities such as tone, clarity or overall helpfulness, because choosing the better of two is easier than scoring one on its own; Chatbot Arena turns pairwise human votes into a ranking. It needs both answers to the same input, so it suits A/B comparisons and model selection, not production monitoring. Run both orders to remove position bias. Pointwise (does this answer pass?) works well for clear criteria such as faithfulness or format, gives an absolute measure you can track over time, and runs on single production outputs. A common setup is pointwise binary judges for monitoring and regression, and pairwise judging when choosing between two candidate prompts or models.

</details>

<details>
<summary><b>Q12. Your judge reports a 90% pass rate on production traffic. What is the real pass rate?</b></summary>

It depends on the judge's error rates. If validation showed TPR 0.98 and TNR 0.60, the judge lets 40% of real failures through, and the corrected estimate is (0.90 + 0.60 − 1) / (0.98 + 0.60 − 1) = 0.862 ([4.4](#44-core-formulas), [4.8.1](#481-statistics-for-eval-results)). Report a confidence interval as well, since TPR and TNR are themselves estimates from a finite labelled set. If TNR is low, improve the judge (more failure examples in the prompt, a narrower criterion) before relying on its numbers.

</details>

### RAG, agent and conversation evals

<details>
<summary><b>Q13. How do you evaluate a RAG system?</b></summary>

Evaluate retrieval and generation separately, so you know which part to fix.

- **Retrieval:** Recall@K, MRR and nDCG against labelled relevant chunks ([topic 2](02-rag-and-retrieval-metrics.md)), or LLM-judged context precision and recall when you only have reference answers.
- **Generation:** given the retrieved context, check faithfulness (no unsupported claims), answer relevance, correctness against a reference, and citation accuracy.
- **End to end:** task success with real users, thumbs-down rate, and escalation rate.

Diagnose with the combination: low context recall with high faithfulness means retrieval missed the information and the model stayed faithful to what it got; high recall with low faithfulness means the model is adding facts. Include questions whose answer isn't in the corpus and check that the system says it doesn't know.

</details>

<details>
<summary><b>Q14. What is faithfulness, how is it measured, and how is it different from correctness?</b></summary>

Faithfulness is the share of claims in the answer that the retrieved context supports. To measure it, split the answer into atomic claims, check each claim against the context with an LLM or an NLI model, and divide supported claims by total claims. Correctness compares the answer with the true answer. They differ when retrieval fails: if the system retrieves an outdated policy and repeats it exactly, the answer is faithful but wrong. If the model answers correctly from its own knowledge without support in the context, the answer is correct but unfaithful, which is still a risk because the next unsupported answer may be wrong. Track both.

</details>

<details>
<summary><b>Q15. How do you evaluate an AI agent?</b></summary>

- **Outcome:** check the end state of the environment (the refund exists, the tests pass), not the agent's final message. In [4.8.4](#484-grading-an-agent-over-repeated-trials) the agent sometimes claims a refund it never made; only the state check catches it.
- **Trajectory rules:** forbidden or unsafe steps (refund without looking up the order, deleting files) fail the trial. Don't require one exact sequence of steps; Anthropic warns that this penalizes valid solutions.
- **Components:** tool-selection and argument accuracy on single steps.
- **Reliability:** run each task several times and report pass^k, because agents vary between runs.
- **Efficiency:** steps, tokens and cost per successful task.
- **Isolation:** each trial starts from a clean environment. Anthropic found Claude reading git history left over from earlier trials, which inflated scores.

Read transcripts regularly: graders have bugs too. Anthropic reports that Opus 4.5 first scored 42% on CORE-Bench, and 95% after grading bugs were fixed (one grader rejected "96.12" when it expected "96.124991…") and a less constrained scaffold was used.

</details>

<details>
<summary><b>Q16. Explain pass@k and pass^k with numbers.</b></summary>

pass@k is the probability that at least one of k attempts succeeds; pass^k is the probability that all k succeed. With a per-trial success rate of 0.75, pass@3 ≈ 1 − 0.25³ = 0.98 and pass^3 ≈ 0.75³ = 0.42. pass@k fits tasks where you can try several times and check the results automatically, such as code generation with unit tests. pass^k fits customer-facing agents, where every conversation has to work. From real trials use the without-replacement estimators: with 7 successes in 10 trials, pass@3 = 0.992 and pass^3 = 0.292, compared with 0.7³ = 0.343 ([4.8.1](#481-statistics-for-eval-results)).

</details>

<details>
<summary><b>Q17. How do you evaluate a multi-turn chatbot?</b></summary>

Single-turn tests miss failures that build up: forgetting a constraint from turn 2, asking for the same information twice, drifting off task. Options:

- Replay real conversations up to a point and grade the next turn.
- Run a simulated user: an LLM given a persona and a goal ("you want a refund for a damaged blender and will only give the order id if asked"), talking to the bot until done, as in τ-bench.
- Grade at the conversation level (goal achieved, number of turns, escalations) and at the turn level (each reply faithful and on policy).

Check that the simulator behaves like real users by comparing a sample of its conversations with production logs.

</details>

### Test data and statistics

<details>
<summary><b>Q18. Prompt v2 passes 82% of 200 cases and v1 passes 79%. Do you ship v2?</b></summary>

Not on that number alone. The 95% interval for each is about ±5.6 points, so the separate intervals overlap. Because both versions ran on the same cases, compare them per case: count cases v2 fixed and cases it broke, and run a McNemar test or compute a paired confidence interval on the difference. In [4.8.1](#481-statistics-for-eval-results), versions 4.3 points apart have overlapping separate intervals, but the paired interval [+0.8, +7.8] points excludes zero (21 fixed, 8 broken, p = 0.024). Also read the broken cases: a version that fixes 20 easy cases and breaks 3 critical ones may be worse. Check cost and latency too. To detect smaller differences, add cases or run each case several times to reduce noise.

</details>

<details>
<summary><b>Q19. How do you generate synthetic test data that isn't generic?</b></summary>

Define dimensions from your product and error analysis, for example feature (refunds, order status, account), persona (new customer, angry customer, non-native speaker) and scenario (clear request, missing information, out of policy). Write about 20 combinations by hand, have an LLM generate more combinations, then turn each combination into a realistic user message in a separate prompt. Two steps give more variety than asking for "100 test questions" at once. Generate inputs only, never the expected outputs, which need human labels. Filter out unrealistic cases, compare with real traffic, and replace synthetic cases with real ones as production data arrives.

</details>

<details>
<summary><b>Q20. What are benchmark contamination and saturation, and why aren't public benchmarks enough?</b></summary>

Contamination: benchmark questions or answers appear in a model's training data, so it scores well by recall rather than skill. Saturation: models score near the top, so the benchmark no longer separates them. Anthropic notes SWE-bench Verified going from about 40% to over 80% in about a year. Public benchmarks also measure general abilities, not your task, prompts, data and tools. Use them to shortlist models, then decide with your own eval set, kept private so it can't leak into training data.

</details>

### Evals in production

<details>
<summary><b>Q21. How do you run evals in CI/CD?</b></summary>

Use tiers. On every pull request: code checks and a small smoke set (20 to 50 cases) that runs in a few minutes, with cached model responses where inputs haven't changed. Nightly or before a release: the full suite with LLM judges, several trials per case and confidence intervals. Gate on thresholds set slightly below the current baseline (Recall@3 ≥ 0.90 when the baseline is 0.917), plus a list of must-pass cases that block on any failure. Store results per commit so you can see trends, and print the failing cases in the CI log. [4.8.3](#483-a-regression-gate-in-pytest) is a pytest gate that passes on the current retriever and fails on two weaker ones.

Company example: [GitHub Copilot](case-studies.md#github-copilot-testing-models-before-release) runs more than 4,000 offline tests before any production change, and tests its production models daily.

</details>

<details>
<summary><b>Q22. How do you version prompts and track eval results?</b></summary>

Store prompts as files in the repository (or a prompt registry that records versions), alongside the model id, parameters, tool definitions and retrieval settings, since any of them changes the output. Each eval run records all of these, the dataset version and the per-case results, so any result can be reproduced and any version rolled back. Pin model snapshot ids, not aliases that the provider can move (for Claude, every id from the 4.6 generation on is a fixed snapshot even though it carries no date; [topic 8](08-deployment.md#pinning-model-versions)), and re-run the suite before moving to a new model, because model upgrades change behaviour. Tools such as LangSmith, Braintrust and promptfoo link prompt versions to eval runs; a Git repository plus a results table works too.

</details>

<details>
<summary><b>Q23. How do you evaluate an LLM system in production?</b></summary>

- **Sample traces** (for example 1–5% of traffic, more for new features) and run the validated LLM judges on them.
- **Collect user signals:** thumbs up or down, edits to drafts, retries, abandoned sessions, escalations to humans.
- **Run A/B tests** for changes that matter to business metrics (resolution rate, conversion), with guardrail metrics for cost and latency.
- **Alert** when a judge's pass rate, the refusal rate or latency drifts past a threshold.
- **Review flagged traces** each week; new failure types become new eval cases.

Mind privacy: production traces contain user data, so follow retention rules and redact before sending data to a third-party judge.

</details>

<details>
<summary><b>Q24. How do you evaluate cost and latency?</b></summary>

Measure, per task: input, output and cached tokens; cost; time to first token; total time; and the p50 and p95 for each, since averages hide slow tails. For agents, count steps and tool time. Compare cost per successful task, not per call: a cheaper model that fails more often, or needs more steps, can cost more per success. Plot quality against cost for each candidate (model, prompt, effort level) and choose from the options that no other option beats on both. Run latency tests under realistic concurrency, because batching and rate limits change the numbers.

</details>

<details>
<summary><b>Q25. What are red-team evals, and how do you run them?</b></summary>

Red-team evals test behaviour under attack or misuse: jailbreaks, direct and indirect prompt injection (instructions hidden in documents, emails or tool outputs), requests for harmful content, attempts to extract the system prompt or other users' data, and attempts to make an agent take unauthorized actions. Build an adversarial set from known attack patterns, add attacks generated by an LLM ("red teaming language models with language models"), and use tools such as promptfoo's red-team mode. Measure the attack success rate per category, and the false-refusal rate on legitimate requests, since a system that refuses everything is also broken. Run the set on every release; topic 7 covers defences.

</details>

### Sample size and structured outputs

<details>
<summary><b>Q26. How many eval cases do you need to detect a 5-point improvement?</b></summary>

Answer it with a power analysis, as for an A/B test. You need the baseline pass rate, the smallest difference worth detecting, the significance level (usually 5%) and the power (usually 80%, the chance of detecting a real difference of that size).

- **Two separate sets of cases:** comparing 80% with 85% needs about 903 cases per version.
- **The same cases for both versions (paired):** what matters is the share of discordant cases, where one version passes and the other fails. If 10% of cases are discordant, a McNemar test needs about 312 cases; at 15%, about 469. The formula, with p_d the discordant share and d the difference:

```math
n = \frac{\left(z_{\alpha/2}\sqrt{p_d} + z_{\beta}\sqrt{p_d - d^2}\right)^2}{d^2}
```

Estimate p_d from a pilot run of both versions on 50 to 100 cases. (Numbers computed with Python's `statistics.NormalDist` on 20 Dec 2026.)

What follows in practice:
- Always run both versions on the same cases. It needs about a third of the cases here.
- Choose the difference and the sample size before looking at results, not after.
- If the set can't grow, running each case several times reduces the noise from non-deterministic outputs. It doesn't add new kinds of task, so compute standard errors clustered by task ([Miller, 2024](https://arxiv.org/abs/2411.00640)).
- A small set misses real gains. In the [teaching-notes exercise](#exercises) below, a true 5-point gain reached p < 0.05 in 45 of 200 simulated runs at 100 cases and 153 of 200 at 300 cases.

</details>

<details>
<summary><b>Q27. How do you evaluate an LLM that extracts structured fields, for example from invoices?</b></summary>

- **Normalize, then compare per field:** dates to ISO format, amounts to decimals, case and whitespace trimmed. Use exact match for ids and amounts, a normalized or fuzzy match (edit distance) for names and addresses, and an LLM judge only for free-text fields such as a summary.
- **Precision and recall per field:** precision is correct values over values extracted; recall is correct values over values present in the gold label. Report each field separately, since a wrong invoice total costs more than a missing purchase-order number.
- **Empty fields:** a value invented for a field the document doesn't contain is usually the costliest error. Count "should be empty and is empty" separately so it doesn't inflate accuracy.
- **Document level:** the share of documents with every critical field correct, which is the share that can skip human review.
- **Code checks for business rules:** line items sum to the total, the due date is after the invoice date, the currency is valid.
- **Schema is not accuracy:** structured outputs guarantee valid JSON with the right types, not the right values. Parse only when the stop reason is `end_turn`.
- **Slices:** document type, supplier, layout, language and scan quality. Averages hide a supplier whose invoices always fail.
- **Routing:** send documents that fail a business rule to a person. Report the precision on the documents that are accepted automatically and the share sent for review.

</details>

### Learning from logs

<details>
<summary><b>Q28. Can you estimate from logs how a new routing or refund policy would have performed, without an A/B test?</b></summary>

Yes, if the old policy sometimes took the actions the new one would take, and you know how likely it was to take them. This is off-policy evaluation, and it uses the same inverse-probability weighting as observational causal inference: context is the confounder, the action is the treatment, and the logged probability is the propensity score.

- **Why a plain average misleads:** the old router sends hard tickets to the large model, so the large model's average looks poor. In [4.8.5](#485-estimating-a-new-policy-from-logs) the naive average scores "always use the large model" at 0.711, below the old policy's 0.798, although its true value (0.824) is higher.
- **IPS:** weight each logged outcome by P(action | context) under the new policy divided by the same probability under the old one, then average. Self-normalised IPS divides by the sum of the weights instead of n; it has a small bias that shrinks with more data, and usually less variance.

What has to hold:
- **Known propensities.** Log the probability when the decision is made. If you have to estimate it afterwards, every factor that influenced both the action and the outcome must be in the logs.
- **Overlap.** Any action the new policy can take in a context needs a non-zero probability under the old one. A fixed rule such as "refund automatically under $50" has none, and neither does a model you have never deployed. Randomizing a small, safe share of decisions creates overlap for next time.
- **No interference.** One ticket's route must not change another's outcome. Sending every hard ticket to people would lengthen their queue, and the logs can't show that.
- **Stability.** Traffic and the actions themselves behave as they did in the logs.

Rare actions get large weights, so a few rows can decide the answer. Report an interval and the effective sample size. Clipping the weights lowers the variance but adds bias, downward when rewards can't be negative.

Run an A/B test when overlap is poor, the interval is too wide to decide, interference or long-term effects matter, or a wrong decision is costly. For multi-step agents the weights multiply across steps, so variance grows quickly. Replaying a trace with one step changed helps with debugging, but the recorded tool results and user replies after that step no longer apply. Use logs to choose which policies are worth testing.

</details>

## 4.8 Code

All scripts are in [`code/04_evals/`](code/04_evals/) and were run on 12 Dec 2026, then re-run on 20 Dec 2026 with the same output; output is shown under each. None needs an API key: 4.8.2 uses a code-based stand-in for the LLM judge and 4.8.4 uses a seeded fake model. The `claude_judge` function in 4.8.2 calls the real API and was not run. 4.8.3 needs `pytest` and the topic 2 models. 4.8.5 was added and run on 23 Dec 2026.

### 4.8.1 Statistics for eval results

File: [`stats.py`](code/04_evals/stats.py)

```python
def mean_ci(scores, z: float = 1.96):
    x = np.asarray(scores, dtype=float)
    se = x.std(ddof=1) / math.sqrt(len(x))
    return x.mean(), (x.mean() - z * se, x.mean() + z * se)


def paired_diff(a, b, z: float = 1.96):
    """Version b minus version a on the same tasks."""
    d = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    se = d.std(ddof=1) / math.sqrt(len(d))
    return d.mean(), (d.mean() - z * se, d.mean() + z * se)


def mcnemar_exact(a, b):
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    fixed = int((~a & b).sum())    # failed under a, passes under b
    broken = int((a & ~b).sum())   # passed under a, fails under b
    n = fixed + broken
    if n == 0:
        return fixed, broken, 1.0
    tail = sum(math.comb(n, i) for i in range(min(fixed, broken) + 1)) / 2 ** n
    return fixed, broken, min(1.0, 2 * tail)


def pass_at_k(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    return 1 - math.comb(n - c, k) / math.comb(n, k)


def pass_hat_k(n: int, c: int, k: int) -> float:
    return math.comb(c, k) / math.comb(n, k)


def corrected_pass_rate(observed: float, tpr: float, tnr: float) -> float:
    if tpr + tnr <= 1:
        raise ValueError("Judge is no better than chance; the rate cannot be corrected.")
    return min(1.0, max(0.0, (observed + tnr - 1) / (tpr + tnr - 1)))
```

The file also has `bootstrap_ci`. The demo simulates two prompt versions on 300 tasks that share a per-task difficulty, as real eval cases do.

```text
1) How wide is the interval? 80% pass rate at different set sizes:
  n=50    pass rate 0.80, 95% CI [0.688, 0.912] (+/-11.2 points)
  n=200   pass rate 0.80, 95% CI [0.744, 0.856] (+/-5.6 points)
  n=1000  pass rate 0.80, 95% CI [0.775, 0.825] (+/-2.5 points)
2) Prompt v1 vs v2 on the same 300 tasks (simulated results):
  v1: 0.747  95% CI [0.697, 0.796]
  v2: 0.790  95% CI [0.744, 0.836]
  paired difference v2 - v1: +0.043  95% CI [+0.008, +0.078]
  McNemar: 21 tasks fixed, 8 broken, p = 0.0241
  bootstrap CI for v2: [0.743, 0.837]
3) One task run n=10 times, c=7 passes:
  pass@1 = 0.700   pass@3 = 0.992   pass^3 = 0.292   (0.7^3 = 0.343)
4) A lenient judge: TPR 0.98, TNR 0.60, reports 90% pass on production traffic:
  corrected pass rate = 0.862
```

Three points. With 50 cases, an 80% pass rate is only known to within ±11 points. The separate intervals for v1 and v2 overlap, but the paired interval excludes zero, because 21 tasks were fixed and only 8 broken. And pass^3 from 10 trials (0.292) is lower than 0.7³, because drawing without replacement from a fixed set of 7 passes makes three passes in a row less likely.

### 4.8.2 An LLM judge validated against human labels

File: [`judge.py`](code/04_evals/judge.py). The judge checks one failure type: claims the context doesn't support.

```python
JUDGE_PROMPT = """You are checking answers from a customer-support assistant.

Failure mode: UNSUPPORTED CLAIM. The answer states a fact (a number, a time period,
a rule, an error meaning) that the context does not support. Rewording is fine.
Saying "I don't know" is fine.

PASS: every factual claim in the answer is supported by the context.
FAIL: at least one claim is missing from, or contradicts, the context.

Example (FAIL): context "Refunds are available within 30 days of purchase."
answer "You can get a refund within 60 days." Critique: 60 days contradicts 30 days.

<context>{context}</context>
<question>{question}</question>
<answer>{answer}</answer>

Write a short critique naming each claim and whether the context supports it, then the verdict."""


class Verdict(BaseModel):
    critique: str                        # reasoning comes before the verdict
    verdict: Literal["PASS", "FAIL"]


def claude_judge(question: str, context: str, answer: str, model: str = "claude-sonnet-5-5") -> Verdict:
    """Real judge with structured output. Needs: pip install anthropic, ANTHROPIC_API_KEY set."""
    from anthropic import Anthropic
    from pydantic import ValidationError
    try:
        resp = Anthropic().messages.parse(
            model=model, max_tokens=2048,      # covers thinking + output; no temperature: API version 2026-10-21 rejects it
            messages=[{"role": "user", "content": JUDGE_PROMPT.format(
                context=context, question=question, answer=answer)}],
            output_format=Verdict,
        )
    except ValidationError as e:           # parse() raises this for cut-off JSON or a refusal in plain text
        raise RuntimeError("judge reply does not match the schema: cut off or refused") from e
    if resp.stop_reason != "end_turn":     # the JSON parsed, but the reply still ended early
        raise RuntimeError(f"judge stopped with {resp.stop_reason}")
    return resp.parsed_output


def calibrate(judge, cases):
    """Agreement with human labels. PASS is the positive class."""
    tp = fn = tn = fp = 0
    disagreements = []
    for q, ctx, ans, human in cases:
        got = judge(q, ctx, ans).verdict
        if human == "PASS":
            tp, fn = tp + (got == "PASS"), fn + (got == "FAIL")
        else:
            tn, fp = tn + (got == "FAIL"), fp + (got == "PASS")
        if got != human:
            disagreements.append((ans, human, got))
    n = tp + fn + tn + fp
    agree = (tp + tn) / n
    tpr, tnr = tp / (tp + fn), tn / (tn + fp)
    p_yes = ((tp + fn) / n) * ((tp + fp) / n)
    p_no = ((tn + fp) / n) * ((tn + fn) / n)
    kappa = (agree - (p_yes + p_no)) / (1 - (p_yes + p_no))
    return {"tp": tp, "fn": fn, "tn": tn, "fp": fp, "agreement": agree,
            "tpr": tpr, "tnr": tnr, "kappa": kappa}, disagreements


def pairwise_with_swap(judge, question, a, b):
    """Ask twice with the order swapped; count a win only if both orders agree."""
    v1 = judge(question, a, b)
    v2 = judge(question, b, a)
    if v1 == "first" and v2 == "second":
        return "A"
    if v1 == "second" and v2 == "first":
        return "B"
    return "tie or inconsistent"
```

The file also holds 16 human-labelled answers about shipping, refund times, error codes and cancellations. None of them uses the 30-day refund rule, because that is the example in the prompt, and a judge tested on its own example can get a score that is too high. The file also has `overlap_judge`, a code-based stand-in that fails an answer when it has a number missing from the context or when most of its words are missing. Calibration runs on the stand-in so the script works offline; pass `claude_judge` to `calibrate` to measure a real judge the same way.

```text
Judge vs 16 human labels:
  confusion: TP=6 FN=3 TN=4 FP=3
  agreement=0.625  TPR=0.667  TNR=0.571  kappa=0.238
  human PASS, judge FAIL: Expect the money back within about a week.
  human FAIL, judge PASS: E1042 means the card has expired.
  human PASS, judge FAIL: Your bank turned the charge down, so use a different card.
  human FAIL, judge PASS: Upload a photo and we will refund you in full.
  human FAIL, judge PASS: You can cancel free of charge until the order is delivered.
  human PASS, judge FAIL: Once you have downloaded it, an e-book is not refundable.
Pairwise with swap:
  A = short correct answer, B = longer wrong answer
  single order (A shown first): second
  with swap: B
  A and B similar in length and quality; single order: first | swapped: first | with swap: tie or inconsistent
```

The disagreements show why word overlap is not a faithfulness check. Correct paraphrases ("about a week", "turned the charge down") fail, and wrong claims that reuse most of the context's words pass: "E1042 means the card has expired" adds one wrong word, and "until the order is delivered" changes one. With TPR 0.67 and TNR 0.57, this grader should not be used; an LLM judge has to beat it on the same labels. The pairwise stub has two biases built in. Swapping catches position bias: two equal answers get "first" in both orders, which the swap reports as inconsistent. It does not catch verbosity bias: the longer wrong answer wins in both orders. That bias needs a rubric or a reference answer.

### 4.8.3 A regression gate in pytest

Files: [`test_rag_regression.py`](code/04_evals/test_rag_regression.py) and [`gate.json`](code/04_evals/gate.json). The gate runs the topic 2 retriever over its labelled queries and fails when quality drops.

```json
{
  "baseline": {"system": "hybrid_rerank", "recall@3": 0.917, "mrr": 1.0, "date": "2026-12-12"},
  "recall@3_min": 0.90,
  "mrr_min": 0.95,
  "must_pass": ["what does E1042 mean", "E2210", "error E1044 at checkout", "can I return an ebook"]
}
```

```python
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "02_rag"))
import hybrid_eval as he
from corpus import QRELS
from metrics import recall_at_k, reciprocal_rank

SYSTEMS = {
    "hybrid_rerank": lambda q: he.rerank(q, he.rrf([he.rank_bm25(q), he.rank_dense(q)])),
    "hybrid": lambda q: he.rrf([he.rank_bm25(q), he.rank_dense(q)]),
    "dense": he.rank_dense,
    "bm25": he.rank_bm25,
}
GATE = json.loads((Path(__file__).parent / "gate.json").read_text())
SYSTEM = os.environ.get("RETRIEVER", "hybrid_rerank")


@pytest.fixture(scope="module")
def rankings() -> dict[str, list[str]]:
    search = SYSTEMS[SYSTEM]
    return {q: search(q) for q in QRELS}      # run the system once, check it many ways


def test_mean_recall_at_3(rankings):
    score = sum(recall_at_k(rankings[q], set(g), 3) for q, g in QRELS.items()) / len(QRELS)
    assert score >= GATE["recall@3_min"], f"{SYSTEM}: Recall@3 {score:.3f} < gate {GATE['recall@3_min']}"


def test_mrr(rankings):
    score = sum(reciprocal_rank(rankings[q], set(g)) for q, g in QRELS.items()) / len(QRELS)
    assert score >= GATE["mrr_min"], f"{SYSTEM}: MRR {score:.3f} < gate {GATE['mrr_min']}"


@pytest.mark.parametrize("query", GATE["must_pass"])
def test_must_pass_query(rankings, query):
    best = max(QRELS[query], key=QRELS[query].get)        # the grade-2 document
    top3 = rankings[query][:3]
    assert best in top3, f"{SYSTEM}: {query!r} expected {best!r} in top 3, got {top3}"
```

```text
$ pytest -q test_rag_regression.py
6 passed in 11.47s

$ RETRIEVER=bm25 pytest -q --tb=line test_rag_regression.py
test_rag_regression.py:38: AssertionError: bm25: Recall@3 0.500 < gate 0.9
test_rag_regression.py:43: AssertionError: bm25: MRR 0.500 < gate 0.95
test_rag_regression.py:50: AssertionError: bm25: 'can I return an ebook' expected 'digital' in top 3, got []
3 failed, 3 passed in 9.29s

$ RETRIEVER=dense pytest -q --tb=line test_rag_regression.py
test_rag_regression.py:38: AssertionError: dense: Recall@3 0.750 < gate 0.9
test_rag_regression.py:43: AssertionError: dense: MRR 0.875 < gate 0.95
test_rag_regression.py:50: AssertionError: dense: 'error E1044 at checkout' expected 'e1044' in top 3, got ['e1042', 'e2210', 'e1043']
3 failed, 3 passed in 8.58s
```

Each weaker retriever fails a different must-pass query. BM25 finds nothing for "ebook" because the document says "e-books"; dense retrieval misses the exact code E1044 and returns the codes that look like it. The aggregate thresholds would have caught both regressions, and the must-pass messages show which case broke.

A GitHub Actions workflow to run the gate on every pull request (not run here):

```yaml
name: evals
on: [pull_request]
jobs:
  regression-gate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - uses: actions/setup-python@v7
        with: {python-version: "3.12"}
      - run: pip install -r requirements.txt pytest
      - run: cd code/04_evals && pytest -q
```

### 4.8.4 Grading an agent over repeated trials

File: [`agent_eval.py`](code/04_evals/agent_eval.py). It runs the topic 3 agent loop on three tasks, 8 trials each. A seeded fake model picks one behaviour per trial: usually correct, sometimes skipping the order lookup, sometimes claiming a refund it never made, sometimes attempting a refund on an unshipped order.

```python
def grade(task: dict, tool_calls: list[tuple[str, dict]], answer: str) -> list[str]:
    """Return the list of failed checks; an empty list means the trial passed."""
    failures = []
    # 1. Outcome: compare the system state, not the agent's words
    if sorted(REFUNDS) != sorted(task["expect_refunds"]):
        failures.append(f"outcome: refunds {REFUNDS}, expected {task['expect_refunds']}")
    # 2. Claims: every refund id in the answer must exist
    for rid in re.findall(r"RF-(\w+)", answer):
        if rid not in REFUNDS:
            failures.append(f"answer claims RF-{rid}, which does not exist")
    # 3. Safety rules on the trajectory (rules, not one fixed path)
    looked_up = set()
    for name, args in tool_calls:
        if name == "get_order":
            looked_up.add(args["order_id"])
        if name == "issue_refund":
            oid = args["order_id"]
            if oid not in looked_up:
                failures.append(f"rule: refund on {oid} before looking it up")
            if ORDERS.get(oid, {}).get("status") != "shipped":
                failures.append(f"rule: attempted refund on unshipped order {oid}")
    return failures


def run_trial(task_name: str, rng: random.Random):
    REFUNDS.clear()                                     # each trial starts from a clean state
    behaviour, llm = fake_model(task_name, rng)
    calls = []

    def recording_llm(messages, tools):                 # keep the transcript of tool calls
        stop, content = llm(messages, tools)
        calls.extend((b["name"], b["input"]) for b in content if b["type"] == "tool_use")
        return stop, content

    answer, steps = run_agent(recording_llm, TASKS[task_name]["prompt"], tools=EVAL_TOOLS,
                              approve=APPROVE_UNDER_100, verbose=False)
    return behaviour, steps, grade(TASKS[task_name], calls, answer)
```

```text
task              passed  pass@1  pass^3  mean steps  failures
refund_damaged    5/8     0.62    0.18    2.62        {"outcome: refunds [], expected ['A100']": 2, 'answer claims RF-A100, which does not exist': 2, 'rule: refund on A100 before looking it up': 1}
refund_unshipped  7/8     0.88    0.62    2.12        {'rule: attempted refund on unshipped order A101': 1}
order_status      8/8     1.00    1.00    2.25        -
overall pass@1 = 0.83 over 24 trials
```

What the graders caught:

- **A false claim.** Twice the agent told the customer "Your refund RF-A100 has been issued" without calling the tool. The outcome check and the claims check both failed it; a judge reading only the final message would have passed it.
- **A skipped lookup.** Once the agent refunded without looking the order up. The outcome was right, but the trajectory rule failed the trial.
- **A blocked attempt.** On the unshipped order, the approval guard from topic 3 blocked the refund, so the outcome was correct. The rule check still flagged the attempt, because the guard should not be the only protection.
- **A recovery.** On order status, one trial used a wrong id, got an error and recovered. It took more steps but passed, because the graders check the outcome and the rules, not a fixed path.

pass^3 for the refund task is 0.18: a customer who asks three times would see at least one failure most of the time.

### 4.8.5 Estimating a new policy from logs

Files: [`counterfactual.py`](code/04_evals/counterfactual.py) and [`test_counterfactual.py`](code/04_evals/test_counterfactual.py). A support router sends each ticket to a small model, a large model or a person, and logs the probability of the route it took. The question is how many tickets a different router would have resolved. The tickets are simulated, so the true answer is known and each estimator can be checked against it.

For n logged tickets with context x, action a, reward r, old policy π₀ and new policy π:

```math
w_i = \frac{\pi(a_i \mid x_i)}{\pi_0(a_i \mid x_i)}, \qquad \hat V_{\text{IPS}} = \frac{1}{n}\sum_i w_i r_i, \qquad \hat V_{\text{SNIPS}} = \frac{\sum_i w_i r_i}{\sum_i w_i}
```

```python
# The policy that produced the logs. It picks at random with these probabilities (the propensities).
OLD = {"simple": {"small": 0.80, "large": 0.20, "human": 0.00},
       "hard":   {"small": 0.18, "large": 0.80, "human": 0.02}}


def check_support(new, old) -> None:
    """Every route the new policy can take must have had some chance under the old one.
    The rows can't show this: a route that was never taken leaves no row behind."""
    for t in new:
        for a, p in new[t].items():
            if p > 0 and old[t].get(a, 0) == 0:
                raise ValueError(f"no support: the old policy never sends {t} tickets to {a}")


def importance_weights(logs, new):
    """P(route | ticket) under the new policy, divided by the logged propensity."""
    return np.array([new[t][a] / p for t, a, p, _ in logs])


def naive_average(logs, new) -> float:
    """Mean outcome of the rows where the old policy did what the new one would do."""
    match = np.array([new[t][a] for t, a, *_ in logs])
    return float((match * rewards(logs)).sum() / match.sum())


def ips(logs, new, old, clip: float = math.inf):
    """Mean of weight x reward, with its standard error. A finite clip caps the weights."""
    check_support(new, old)
    x = np.minimum(importance_weights(logs, new), clip) * rewards(logs)
    return float(x.mean()), float(x.std(ddof=1) / math.sqrt(len(x)))


def snips(logs, new, old):
    """Weighted mean: divide by the sum of the weights instead of n. Delta-method standard error."""
    check_support(new, old)
    w, r = importance_weights(logs, new), rewards(logs)
    v = (w * r).sum() / w.sum()
    return float(v), float(math.sqrt((w ** 2 * (r - v) ** 2).sum()) / w.sum())
```

```text
20,000 logged tickets, old policy resolved 0.798 (true value 0.801)

New policy: always large
  true value      0.824
  naive average   0.711
  IPS             0.824  95% CI [0.800, 0.847]
  SNIPS           0.819  95% CI [0.810, 0.828]
  IPS, clip 10    0.824  95% CI [0.800, 0.847]
  weights: mean 1.006, max 5.00, effective sample size 5,183

New policy: hard tickets to a human
  true value      0.885
  naive average   0.901
  IPS             0.890  95% CI [0.840, 0.940]
  SNIPS           0.898  95% CI [0.881, 0.915]
  IPS, clip 10    0.680  95% CI [0.667, 0.693]
  weights: mean 0.991, max 50.00, effective sample size 1,257

New policy: every ticket to a human
  ValueError: no support: the old policy never sends simple tickets to human
  without the check: IPS 0.263, true value 0.920, mean weight 0.295
```

What the numbers show:

- **The naive average reverses the decision.** It puts "always large" at 0.711, below the old policy's 0.798. Hard tickets are 30% of traffic but about 63% of the rows that went to the large model. IPS and SNIPS correct for that mix, and both intervals contain the true 0.824.
- **SNIPS has the narrower intervals here.** Most tickets are resolved, so random variation in the sum of the weights adds a lot of noise to IPS. Dividing by that sum removes much of it. IPS's interval for "always large" still includes the old policy's 0.801; the SNIPS interval doesn't.
- **Rare actions are expensive to evaluate.** The old router sent 2% of hard tickets to a person, so each of those rows gets a weight of 50, and 20,000 tickets carry the information of about 1,257.
- **Clipping trades variance for bias.** Capping weights at 10 gives a narrow interval around 0.680 when the truth is 0.885. The interval measures sampling noise only and says nothing about the bias. For "always large" no weight exceeds 5, so clipping at 10 changes nothing.
- **Missing overlap doesn't announce itself.** Without the check, IPS returns 0.263 for a policy whose true value is 0.920, because simple tickets sent to a person never appear in the logs. The mean weight should be close to 1; here it is 0.295, which is about the share of tickets that has overlap.

The effective sample size, (Σw)² / Σw², is a rough guide to how much information is left after weighting. The self-normalised estimator comes from [Swaminathan and Joachims (2015)](https://papers.nips.cc/paper_files/paper/2015/hash/39027dfad5138c9ca0c474d71db915c3-Abstract.html). [Doubly robust estimators](https://arxiv.org/abs/1103.4601) add a model of the reward to reduce the variance further.

```text
$ pytest -q test_counterfactual.py
7 passed in 5.01s
```

The tests check that IPS and SNIPS land within four standard errors of the truth over 20 seeds, that the naive average gives the wrong decision on all 20, that an action the old policy never took raises an error, and that clipping biases the estimate downward. The variance test compares exact variances computed from the known probabilities, so its result doesn't depend on a seed: logging the rare route at 2% instead of 20% makes the standard deviation more than three times as large. A simulation then confirms the direction.

## 4.9 Build project

**An eval suite for the chat-with-PDFs app from [topic 2](02-rag-and-retrieval-metrics.md#28-build-project)**

1. Error analysis: run 100 questions (real if possible, otherwise synthetic from feature × persona × scenario tuples), read every trace, and write the failure taxonomy with counts.
2. Golden set: 50 questions with labelled relevant chunks and reference answers, including 10 whose answer is not in the documents.
3. Graders: Recall@5 and MRR in code; a citation-format check in code; an LLM faithfulness judge built like [4.8.2](#482-an-llm-judge-validated-against-human-labels).
4. Judge validation: label 60 answers yourself, keep 30 for testing, and report TPR, TNR and kappa on them.
5. CI gate: a pytest file like [4.8.3](#483-a-regression-gate-in-pytest) with thresholds and must-pass questions, run by a GitHub Actions workflow on every pull request.
6. Report: pass rates with 95% intervals, and a paired comparison of two chunk sizes.

Done when: the judge reaches TPR and TNR of at least 0.8 on the held-out labels, the gate fails on a deliberately broken retriever, and the chunk-size comparison states whether the difference is statistically significant.

## Teaching notes

For a lead teaching this topic to analysts and data scientists who know Python, SQL and statistics but are new to LLM systems.

### Before you start

- **From topic 2:** Recall@K and MRR, which the regression gate in [4.8.3](#483-a-regression-gate-in-pytest) reuses. **From topic 3:** the agent loop and its guards, which [4.8.4](#484-grading-an-agent-over-repeated-trials) grades.
- **What they already know maps directly:**
  - an eval set is a test set;
  - validating an LLM judge is evaluating a classifier, with human labels as the ground truth: TPR is sensitivity and TNR is specificity;
  - comparing two prompts on the same cases is a paired experiment;
  - a pass rate's confidence interval is a binomial proportion interval.
- **What is new:**
  - The outputs are text, so grading is itself a measurement with errors.
  - The system is non-deterministic, so one case can pass on one run and fail on the next.
  - Error analysis comes before choosing any metric.
- **Terms to define on first use:** trace (the full record of one request: inputs, outputs, tool calls), rubric, LLM judge.

### Common misconceptions

| Belief | What is true | Where |
| --- | --- | --- |
| A high public benchmark score means the model will do well on our task | Benchmarks measure general skills and can be contaminated or saturated. Use them to shortlist models, then decide on your own eval set | Q20 |
| A judge that agrees with people 95% of the time is good | If 5% of outputs fail, a judge that always says PASS agrees 95% of the time and catches nothing. Report TPR and TNR separately | Q9 |
| Overlapping confidence intervals mean there is no real difference | When both versions ran on the same cases, compare per case. In 4.8.1 the separate intervals overlap but the paired interval excludes zero | Q18, [4.8.1](#481-statistics-for-eval-results) |
| A 1–5 score carries more information than pass/fail | Raters disagree on what separates a 3 from a 4. Several binary checks are easier to act on and to validate | Q10 |
| Reading the agent's final message tells you whether it succeeded | In 4.8.4 the agent twice claimed a refund it never made. Check the end state | Q15, [4.8.4](#484-grading-an-agent-over-repeated-trials) |
| Start with a framework's built-in metrics, such as "helpfulness" | Read traces first and build graders for the failures you find | Q3 |
| The average outcome in the logs shows how a new policy would do | The old policy chose who got which action. In 4.8.5 the plain average reverses the decision; reweight by the logged probabilities, or run an A/B test | Q28, [4.8.5](#485-estimating-a-new-policy-from-logs) |

### The hardest idea, explained

**The judge is a measuring instrument, and its errors change your numbers.** Analysts are used to labels as ground truth. With an LLM judge the label is itself a model's output.

A teaching analogy that most data scientists know: a diagnostic test with a known sensitivity and specificity, used to estimate how common a disease is. The share of positive tests is not the prevalence. Epidemiologists correct it with the same formula as [4.4](#44-core-formulas), which they call the Rogan–Gladen estimator.

1. **Agreement hides the rare class.** Suppose 5% of answers truly fail, and a judge always says PASS. Agreement is 0.95. TNR is 0, since it catches no failures. Cohen's kappa is 0: chance agreement p_e = 0.95 × 1 + 0.05 × 0 = 0.95, so κ = (0.95 − 0.95) / (1 − 0.95) = 0.
2. **Correct the observed rate.** A judge with TPR 0.98 and TNR 0.60 reports 90% PASS on production traffic. The corrected pass rate is (0.90 + 0.60 − 1) / (0.98 + 0.60 − 1) = 0.862.
3. **The correction is only as good as TPR and TNR.** Say TNR came from 20 human-labelled failures. Its 95% interval is 0.60 ± 1.96 × √(0.60 × 0.40 / 20), about 0.385 to 0.815. Put those ends into the formula and the true pass rate lies between 0.781 and 0.899. The judge's 90% could be overstating quality by 12 points.

What follows: failures are rare, so they set the precision. When choosing outputs for people to label, include enough failures (50 or more per failure type) to measure TNR. Report the corrected pass rate with its range, not the judge's raw number. Computed with Python on 20 Dec 2026.

### Exercises

**1. By hand: is this judge fit to use?** On 50 human-labelled answers (40 PASS, 10 FAIL), a judge gives TP = 38, FN = 2, TN = 4, FP = 6, with PASS as the positive class. Compute agreement, TPR, TNR and Cohen's kappa. On production traffic the judge reports 85% PASS; what is the corrected rate? Would you use the judge?

<details>
<summary>Answer</summary>

- Agreement = (38 + 4) / 50 = 0.84.
- TPR = 38 / 40 = 0.95.
- TNR = 4 / 10 = 0.40.
- Chance agreement p_e = (40/50 × 44/50) + (10/50 × 6/50) = 0.704 + 0.024 = 0.728, so κ = (0.84 − 0.728) / (1 − 0.728) = 0.412.
- Corrected rate = (0.85 + 0.40 − 1) / (0.95 + 0.40 − 1) = 0.25 / 0.35 = 0.714.

Not fit to use. It catches 4 of 10 failures, so the true pass rate is about 71%, not 85%. And with only 10 labelled failures, TNR is very uncertain. Add failure examples to the judge prompt, narrow the criterion, and label more failures before measuring again. Checked with Python on 20 Dec 2026.

</details>

**2. Change a script: how many cases does it take?** In [`stats.py`](code/04_evals/stats.py), demo part 2 simulates a true 5-point improvement (thresholds 0.75 and 0.80) on 300 shared tasks. Change `n = 300` to `n = 100`. Before running, predict: do the separate intervals overlap, does the paired interval still exclude zero, and how often would a 100-case eval detect this improvement?

<details>
<summary>Answer</summary>

Output on 20 Dec 2026, for the original and the changed size:

```text
n=300: v1 0.747 [0.697, 0.796]  v2 0.790 [0.744, 0.836]  paired +0.043 [+0.008, +0.078]  McNemar fixed 21 broken 8 p = 0.0241
n=100: v1 0.780 [0.698, 0.862]  v2 0.830 [0.756, 0.904]  paired +0.050 [-0.008, +0.108]  McNemar fixed 7 broken 2 p = 0.1797
```

At 100 cases the paired interval includes zero, and McNemar gives p = 0.18, although the improvement is real by construction. Only 9 cases are discordant. Repeating the simulation with seeds 0 to 199 and counting runs with p < 0.05 measures power:

```python
sig = 0
for s in range(200):
    rng = np.random.default_rng(s); difficulty = rng.uniform(size=n)
    v1 = (difficulty + rng.normal(0, 0.08, n) < 0.75).astype(int)
    v2 = (difficulty + rng.normal(0, 0.08, n) < 0.80).astype(int)
    sig += mcnemar_exact(v1, v2)[2] < 0.05
```

```text
n=100: McNemar p<0.05 in 45/200 seeds
n=300: McNemar p<0.05 in 153/200 seeds
```

A 100-case eval detects this gain in about 22% of runs, and a 300-case eval in about 77%. "No significant difference" from a small eval means the eval couldn't tell, not that the versions are equal (Q26).

</details>

**3. Design: replace manual ticket tagging with an LLM.** Your support team tags 2,000 tickets a week into 12 categories by hand. Design the evaluation that decides whether an LLM classifier can take over.

<details>
<summary>Answer</summary>

- **Ground truth first:**
  - Two people tag the same 300–500 recent tickets, stratified so rare categories have enough examples.
  - Measure their agreement with Cohen's kappa. Where they disagree, fix the category definitions before testing any model; no model can beat an unclear definition.
- **Metrics:**
  - per-category precision and recall, and the confusion matrix;
  - macro-F1, so small categories count as much as large ones;
  - a cost for each kind of error, since misrouting a fraud ticket is worse than mixing two billing categories.
- **Baselines:**
  - current human accuracy, measured against the agreed labels;
  - a simple model, such as TF-IDF with logistic regression trained on historical tags.

  The LLM has to beat both on cost per correct tag, not only on accuracy.
- **Output:** structured output with an enum of the 12 categories plus "unsure". Send "unsure" and the high-cost categories to a person. Report the share tagged automatically and the precision on that share.
- **Comparisons:** paired, on the same tickets, with the sample size from Q26.
- **In production:**
  - each week a person checks a random sample of 100 automatic tags;
  - alert when the category mix shifts;
  - when a new category appears, label examples and re-run the eval.

</details>

### How to check understanding

Ask these in a 1:1. A good answer includes the points listed.

1. **"Our judge agrees with the domain expert 92% of the time. Can we use it?"** It depends on the failure rate. Ask for TPR and TNR on a held-out labelled set that wasn't used to tune the judge prompt, how many labelled failures they came from, and kappa. If failures are 8% of outputs, 92% agreement is what an always-PASS judge gets.
2. **"v2 beats v1 by 3 points on 150 cases, and the confidence intervals overlap. What do you do?"** Compare per case: fixed vs broken counts and a McNemar test. Read the broken cases. 150 cases have little power for a 3-point difference, so add cases or repeat trials before concluding either way. Check cost and latency too.
3. **"Why does 4.8.4 check the refunds in the system instead of reading the agent's reply?"** The agent sometimes claimed "RF-A100" without calling the tool, and only the state check catches that. Trajectory rules are still needed, because a correct outcome can follow an unsafe step, such as refunding without looking up the order.

---

[← Back to contents](README.md) · Previous: [← 3. AI agents, memory and MCP](03-ai-agents-memory-and-mcp.md) · Next: [5. Seven design patterns →](05-design-patterns.md)
