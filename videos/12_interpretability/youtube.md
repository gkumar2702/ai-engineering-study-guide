# YouTube text

**Title:** Interpretability, Tested: SHAP, Logit Lens, Probes, Steering, Patching, Sparse Autoencoders

**Description:**

Why did the model say that? This lesson explains the most important methods of interpretability, and tests them on real, small models. You see how Shapley values explain one decision, why an important fact can suddenly look unimportant, why attention isn't an explanation, how the word "Paris" appears layer by layer in GPT-2, what a probe can show and what it can't, how one direction changes the tone of a text, which parts of the model find the right name in a sentence, how a mechanism can be switched off, why single neurons are hard to read, and whether a model tells the real reason for its answer. The main idea: if you find information inside a model, you don't know yet that the model uses it. You have to change something, and see if the answer changes.

This is the last of 12 lessons. It helps to know lesson 1 (LLM basics).

Lesson 12 of 12. All lessons in order: https://www.youtube.com/playlist?list=PLIggSWRWr4Yc
Study guide with notes, code and tests: https://github.com/gkumar2702/ai-engineering-study-guide

Chapters:
0:00 Why did it say that?
1:59 Explaining one decision
5:05 When two facts say the same
7:33 Which words mattered?
10:31 Reading layer by layer
13:00 Reading with a probe
15:04 Changing a direction
18:09 Which part does the work?
21:07 A mechanism you can name
23:50 Why neurons are hard to read
27:31 Does it tell the real reason?
30:43 What you can use today

The tests were made for this lesson on one laptop (Apple M3, 8 GB) in December 2026, with GPT-2 small (MIT licence) and Qwen2.5-1.5B-Instruct (Apache 2.0). These are small models, and large models can behave differently. The customers and the data of the risk model are invented. The hint test has 40 questions, and only 13 answers moved to the hint, so it can't give an exact percentage. Numbers about large models come from the publications below. This video isn't sponsored, and it isn't connected with any of the companies.

Sources:
SHAP, Lundberg and Lee: https://arxiv.org/abs/1705.07874
Integrated gradients, Sundararajan and others: https://arxiv.org/abs/1703.01365
Attention is not Explanation, Jain and Wallace: https://arxiv.org/abs/1902.10186
Attention sinks, Xiao and others: https://arxiv.org/abs/2309.17453
Tuned lens, Belrose and others: https://arxiv.org/abs/2303.08112
Control tasks for probes, Hewitt and Liang: https://arxiv.org/abs/1909.03368
Steering, Turner and others: https://arxiv.org/abs/2308.10248
Refusal and one direction, Arditi and others: https://arxiv.org/abs/2406.11717
The Geometry of Refusal, Wollschläger and others: https://arxiv.org/abs/2502.17420
Names in a sentence (IOI), Wang and others: https://arxiv.org/abs/2211.00593
Induction heads, Olsson and others: https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html
Neurons with several meanings, Olah and others: https://distill.pub/2020/circuits/zoom-in/
Superposition, Elhage and others: https://transformer-circuits.pub/2022/toy_model/index.html
Features in Claude 3 Sonnet, Templeton and others: https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html
On the Biology of a Large Language Model, Lindsey and others: https://transformer-circuits.pub/2025/attribution-graphs/biology.html
Sparse autoencoders and simple probes (Google DeepMind, 2025): https://www.alignmentforum.org/posts/4uXCAJNuPKtKBsi28/sae-progress-update-2-draft
Reasoning models don't always say what they think (Anthropic): https://www.anthropic.com/research/reasoning-models-dont-say-think
Chain of Thought Monitorability, Korbak and others: https://arxiv.org/abs/2507.11473
Priorities update, December 2026 (Anthropic): https://transformer-circuits.pub/2026/priorities-update/index.html

Voice: Kokoro (Apache 2.0). The narration is a synthetic voice.

**Tags:** interpretability, explainable AI, mechanistic interpretability, SHAP, Shapley values, logit lens, probing, activation steering, activation patching, induction heads, superposition, sparse autoencoder, chain of thought faithfulness, GPT-2, AI engineering
