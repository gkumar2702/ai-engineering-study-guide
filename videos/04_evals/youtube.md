# YouTube text

**Title:** LLM Evals Explained: Test Sets, LLM Judges, Statistics, RAG and Agent Evals

**Description:**

You changed one sentence in your prompt, and the answers look better. Are they? This lesson shows how to measure it: read failures first, build a test set, choose between code checks, an LLM judge and people, and check the judge before you believe it. It then covers confidence intervals, comparing two versions case by case (McNemar test), how many cases you need, faithfulness and recall for RAG, pass@k and pass^k for agents, regression tests, cost per success, and what old logs can and can't tell you.

It helps to know the earlier lessons on language models, retrieval (RAG) and agents.

Lesson 4 of 12. All lessons in order: https://www.youtube.com/playlist?list=PLIggSWRWr4Yc
Study guide with notes, code and tests: https://github.com/gkumar2702/ai-engineering-study-guide

Chapters:
0:00 What an eval is
2:05 Start by reading
4:32 Building a test set
7:13 Three ways to grade
9:36 A model as a judge
14:29 Can you trust the judge?
18:15 Is it really better?
22:21 Evals for RAG and agents
26:12 Evals in production
29:57 Common mistakes and recap

The judge experiments in chapters 5 and 6 are real output from Qwen2.5-1.5B-Instruct (Apache 2.0), a small model, on 48 support answers and 36 pairs that were written and labelled by hand. They are an illustration, not a benchmark, and a larger model will usually judge better. The comparison of two prompts, the refund agent and the router logs are simulations. Slides marked "example", "simulation" or "calculated" are not measurements.

Sources:
Demystifying evals for AI agents, Anthropic: https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents
LLM Evals FAQ, Hamel Husain and Shreya Shankar: https://hamel.dev/blog/posts/evals-faq/
Using LLM-as-a-judge, Hamel Husain: https://hamel.dev/blog/posts/llm-judge/
Judging LLM-as-a-judge with MT-Bench and Chatbot Arena: https://arxiv.org/abs/2306.05685
Large language models are not fair evaluators: https://arxiv.org/abs/2305.17926
Adding error bars to evals, Evan Miller: https://arxiv.org/abs/2411.00640
Evaluating large language models trained on code (pass@k): https://arxiv.org/abs/2107.03374
τ-bench (pass^k): https://arxiv.org/abs/2406.12045
Faithfulness, Ragas: https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/
The self-normalized estimator for counterfactual learning: https://papers.nips.cc/paper_files/paper/2015/hash/39027dfad5138c9ca0c474d71db915c3-Abstract.html
Model: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct

Voice: Kokoro (Apache 2.0). The narration is a synthetic voice.

**Tags:** LLM evals, LLM as a judge, AI evaluation, RAG evaluation, agent evals, faithfulness, McNemar test, confidence interval, pass@k, error analysis, golden dataset, AI engineering
