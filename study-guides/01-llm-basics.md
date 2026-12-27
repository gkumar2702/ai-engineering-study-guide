# Study guide, week 1: LLM basics

**11–17 January 2027** · [Topic file](../01-llm-basics.md) · [All study guides](README.md) · [Dated plan](../STUDY_GUIDE.md#dated-plan-11-january-to-11-april-2027)

By Sunday you should be able to:

- trace one request from text to tokens to the next token
- explain attention and the KV cache, with their formulas
- say why temperature 0 can still give different answers
- estimate the monthly cost of an LLM feature on paper

Do the [setup](../STUDY_GUIDE.md#setup-and-costs) before Monday (1 h).

## The week in 7–10 AM mornings

| Day | Session | Time |
| --- | --- | --- |
| Mon | [1. Concepts](#1-concepts) | 2 h |
| Tue | [2. Depth and videos](#2-depth-and-videos) | up to 3 h |
| Wed | [3. MOOC part](#3-mooc-part) | 2 h |
| Thu | [4. Code and exercises](#4-code-and-exercises) | 2.5 h |
| Fri | [5. Questions](#5-questions), [6. Revision and practice](#6-revision-and-practice) | 2.5 h |
| Sat | [7. Build project](#7-build-project) | 3 h |
| Sun | [8. Close the week](#8-close-the-week), then catch up | 0.5 h |

The time left in each morning is for catching up and for questions you marked ✗.

## 1. Concepts

- [ ] Watch first: [3Blue1Brown: LLMs explained briefly](https://www.youtube.com/watch?v=LPZh9BOjkQs) (8 min)
- [ ] Cover the "What is true" column of [Common misconceptions](../01-llm-basics.md#common-misconceptions) and answer each one
- [ ] Read [1.1 How one request flows through the model](../01-llm-basics.md#11-how-one-request-flows-through-the-model)
- [ ] Read [1.2 Key concepts](../01-llm-basics.md#12-key-concepts). Write down each term you can't explain in one sentence
- [ ] Watch the lesson video: [LLM Basics: How a Large Language Model Works, Step by Step](https://youtu.be/rd89_vralvo) (33 min)

## 2. Depth and videos

- [ ] Read [the hardest idea](../01-llm-basics.md#the-hardest-idea-explained): "Why decode is limited by memory bandwidth, and what follows from it"
- [ ] Read [1.3 Core formulas](../01-llm-basics.md#13-core-formulas)
- [ ] Videos: 3Blue1Brown chapters 5 and 6 (53 min); Karpathy, Intro to LLMs (1 h). Links are in [Read and watch](../01-llm-basics.md#14-read-and-watch)

## 3. MOOC part

- [ ] [CS224N: the transformers and pretraining lectures](../01-llm-basics.md#moocs-full-online-courses) (about 2 h). Lecture details are in the [MOOC plan](../STUDY_GUIDE.md#moocs-weekly-parts-and-full-courses)

## 4. Code and exercises

Run each script, compare your output with the page, change one parameter and predict the result first.

- [ ] [1.6.1 Train a BPE tokenizer from scratch](../01-llm-basics.md#161-train-a-bpe-tokenizer-from-scratch)
- [ ] [1.6.2 Scaled dot-product and multi-head attention in NumPy](../01-llm-basics.md#162-scaled-dot-product-and-multi-head-attention-in-numpy)
- [ ] [1.6.3 Temperature, top-k and top-p sampling](../01-llm-basics.md#163-temperature-top-k-and-top-p-sampling)
- [ ] [1.6.4 The KV cache gives the same output with less work](../01-llm-basics.md#164-the-kv-cache-gives-the-same-output-with-less-work)
- [ ] [1.6.5 Count tokens and get structured output with the Anthropic SDK](../01-llm-basics.md#165-count-tokens-and-get-structured-output-with-the-anthropic-sdk)
- [ ] [1.6.6 Check that a schema asks for reasoning first](../01-llm-basics.md#166-check-that-a-schema-asks-for-reasoning-first)
- [ ] [Exercise 1](../01-llm-basics.md#exercises): By hand: KV cache for a larger model
- [ ] [Exercise 2](../01-llm-basics.md#exercises): Change a script: temperature and the nucleus

## 5. Questions

Answer aloud before you open each one, and mark it ✓, partly or ✗. **★** marks a checkpoint question; do these first, then the ones marked **new**. If you run out of time, leave the rest for revision.

**[Fundamentals](../01-llm-basics.md#fundamentals)**

- [ ] Q1. What is a token, and why do LLM APIs bill per token instead of per word?
- [ ] Q2. Walk me through what happens inside a decoder-only transformer when it generates one token. ★
- [ ] Q3. Explain self-attention. Why divide by √d_k?
- [ ] Q4. Why use several attention heads? What are MQA and GQA?
- [ ] Q5. How does attention cost grow with sequence length, and how do long-context models handle it?
- [ ] Q6. Why do transformers need positional encodings? How does RoPE work?
- [ ] Q7. Compare encoder-only, decoder-only and encoder-decoder models.

**[Generation and inference](../01-llm-basics.md#generation-and-inference)**

- [ ] Q8. With temperature 0, do you get the same answer every time?
- [ ] Q9. Top-k vs top-p: how do they differ, and which would you use?
- [ ] Q10. What is the KV cache, and why does it matter in production? ★
- [ ] Q11. Why is prefill fast and decode slow? Why do output tokens cost more than input tokens? ★
- [ ] Q12. The context window is full. What do you do? Is a longer context always better?

**[Prompting and output control](../01-llm-basics.md#prompting-and-output-control)**

- [ ] Q13. What goes in the system prompt? When do few-shot examples and chain-of-thought help?
- [ ] Q14. How do you get reliable JSON from an LLM?
- [ ] Q15. How does function calling work? Does the model execute the tool?
- [ ] Q16. What is a reasoning model, and when would you not use one?

**[Training, reliability and cost](../01-llm-basics.md#training-reliability-and-cost)**

- [ ] Q17. What do pretraining, SFT, RLHF and DPO each do?
- [ ] Q18. Why do LLMs hallucinate, and how do you reduce it?
- [ ] Q19. What is a mixture-of-experts model? Explain total vs active parameters.
- [ ] Q20. How would you estimate the monthly cost of an LLM feature? ★
- [ ] Q21. What is prompt caching, and how does it differ from semantic caching?

**[Evaluation and scaling](../01-llm-basics.md#evaluation-and-scaling)**

- [ ] Q22. What is perplexity, and when is it the wrong metric? **new**
- [ ] Q23. What do scaling laws say, and why are small models now trained on far more data than Chinchilla recommends? **new**

**[Structured output and reasoning](../01-llm-basics.md#structured-output-and-reasoning)**

- [ ] Q24. Does forcing JSON output make a model worse? **new**

## 6. Revision and practice

- [ ] There's nothing to revise in week 1, so finish the questions from session 5 (30 min)
- [ ] 8–10 questions from the [practice sets](../01-llm-basics.md#practice-questions-online) (30 min)

## 7. Build project

- [ ] [Streaming CLI chatbot with a token counter](../01-llm-basics.md#17-build-project). Build the smallest version that works and measure one thing

## 8. Close the week

- [ ] [Exercise 3](../01-llm-basics.md#exercises), aloud in 15 minutes: Design: an audit wants identical answers
- [ ] The [check questions](../01-llm-basics.md#how-to-check-understanding), aloud
- [ ] Add anything you couldn't answer to your revision list

## If you only have three hours

Watch the first video, read [1.2 Key concepts](../01-llm-basics.md#12-key-concepts) and [the hardest idea](../01-llm-basics.md#the-hardest-idea-explained), then answer Q2, Q10, Q11, Q20 and the check questions.

---

[All study guides](README.md) · [Week 2 →](02-rag-and-retrieval-metrics.md)
