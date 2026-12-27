# Study guide, week 8: Deployment

**1–7 March 2027** · [Topic file](../08-deployment.md) · [All study guides](README.md) · [Dated plan](../STUDY_GUIDE.md#dated-plan-11-january-to-11-april-2027)

By Sunday you should be able to:

- choose between an API, a managed platform and self-hosting, with numbers
- calculate GPU memory for a model and its KV cache
- explain continuous batching, quantization and speculative decoding
- release a model with a canary and a rollback rule

The build project needs a rented GPU for a few hours.

## The week in 7–10 AM mornings

| Day | Session | Time |
| --- | --- | --- |
| Mon | [1. Concepts](#1-concepts) | 2 h |
| Tue | [2. Depth and videos](#2-depth-and-videos) | up to 3 h |
| Wed | [3. MOOC part](#3-mooc-part) | 2 h |
| Thu | [4. Code and exercises](#4-code-and-exercises) | 2.5 h |
| Fri | [5. Questions](#5-questions), [6. Mini mock](#6-mini-mock) | 2.5 h |
| Sat | [7. Build project](#7-build-project) | 3 h |
| Sun | [8. Close the week](#8-close-the-week), then catch up | 0.5 h |

The time left in each morning is for catching up and for questions you marked ✗.

## 1. Concepts

- [ ] Watch first: [IBM: What is vLLM?](https://www.youtube.com/watch?v=McLdlg5Gc9s) (5 min)
- [ ] Cover the "What is true" column of [Common misconceptions](../08-deployment.md#common-misconceptions) and answer each one
- [ ] Read [8.1 API or self-hosting](../08-deployment.md#81-api-or-self-hosting)
- [ ] Read [8.3 Key concepts](../08-deployment.md#83-key-concepts). Write down each term you can't explain in one sentence
- [ ] Watch the lesson video: [LLM Deployment Explained: GPU Memory, Batching, Scaling and Safe Releases](https://youtu.be/AeRX1yhlo7w) (35 min)

## 2. Depth and videos

- [ ] Read [the hardest idea](../08-deployment.md#the-hardest-idea-explained): "Why decoding is limited by memory bandwidth, and why batching helps until the KV cache gets in the way"
- [ ] Read [8.2 Serving stack](../08-deployment.md#82-serving-stack)
- [ ] Read [8.4 GPU memory and the formulas behind it](../08-deployment.md#84-gpu-memory-and-the-formulas-behind-it)
- [ ] Read [8.5 Inference optimizations](../08-deployment.md#85-inference-optimizations)
- [ ] Read [8.6 Serving engines and platforms](../08-deployment.md#86-serving-engines-and-platforms)
- [ ] Read [8.7 Scaling: autoscaling, cold starts, regions](../08-deployment.md#87-scaling-autoscaling-cold-starts-regions)
- [ ] Read [8.8 Releasing models safely](../08-deployment.md#88-releasing-models-safely)
- [ ] Read [8.9 Monitoring](../08-deployment.md#89-monitoring)
- [ ] Videos: IBM, speculative decoding (10 min); GPTQ vs GGUF vs AWQ (16 min). Links are in [Read and watch](../08-deployment.md#810-read-and-watch)

## 3. MOOC part

- [ ] [MIT 6.5940 lectures 5 and 13](../08-deployment.md#moocs-full-online-courses) (about 2 h). Lecture details are in the [MOOC plan](../STUDY_GUIDE.md#moocs-weekly-parts-and-full-courses)

## 4. Code and exercises

Run each script, compare your output with the page, change one parameter and predict the result first.

- [ ] [8.12.1 GPU memory calculator](../08-deployment.md#8121-gpu-memory-calculator)
- [ ] [8.12.2 Batching and KV cache allocation](../08-deployment.md#8122-batching-and-kv-cache-allocation)
- [ ] [8.12.3 Quantization](../08-deployment.md#8123-quantization)
- [ ] [8.12.4 Speculative decoding](../08-deployment.md#8124-speculative-decoding)
- [ ] [8.12.5 Cost per 1,000 requests](../08-deployment.md#8125-cost-per-1000-requests)
- [ ] [8.12.6 Canary releases and drift](../08-deployment.md#8126-canary-releases-and-drift)
- [ ] [8.12.7 Tests](../08-deployment.md#8127-tests)
- [ ] [8.12.8 Serving an open model with vLLM](../08-deployment.md#8128-serving-an-open-model-with-vllm)
- [ ] [8.12.9 Energy per request and a site's power budget](../08-deployment.md#8129-energy-per-request-and-a-sites-power-budget)
- [ ] [8.12.10 Pinning model versions](../08-deployment.md#81210-pinning-model-versions)
- [ ] Run `pytest -q` in `code/08_deployment`
- [ ] [Exercise 1](../08-deployment.md#exercises): By hand: will it fit, and how fast?
- [ ] [Exercise 2](../08-deployment.md#exercises): Change a script: a canary at low traffic, and a looser rollback threshold

## 5. Questions

Answer aloud before you open each one, and mark it ✓, partly or ✗. **★** marks a checkpoint question; do these first, then the ones marked **new**. If you run out of time, leave the rest for revision.

**[Choosing how to serve](../08-deployment.md#choosing-how-to-serve)**

- [ ] Q1. When would you self-host an open model instead of using an API? ★
- [ ] Q2. Compare the cost of self-hosting with an API for a given workload.
- [ ] Q3. What does a serving engine like vLLM do that `model.generate()` doesn't?
- [ ] Q4. When do local models with GGUF and llama.cpp make sense?
- [ ] Q5. When would you use a managed platform such as AWS Bedrock instead of calling a model provider's API directly, or instead of self-hosting? ★

**[GPU memory and inference](../08-deployment.md#gpu-memory-and-inference)**

- [ ] Q6. How much GPU memory does it take to serve Llama 3.1 8B? ★
- [ ] Q7. What is the KV cache, and why does it matter for serving?
- [ ] Q8. Explain PagedAttention.
- [ ] Q9. Static vs continuous batching: what's the difference? ★
- [ ] Q10. How does quantization affect quality and speed?
- [ ] Q11. How does speculative decoding work, and when does it help?
- [ ] Q12. A 70B model doesn't fit on one GPU. What are the options?

**[Scaling](../08-deployment.md#scaling)**

- [ ] Q13. How would you autoscale an LLM serving cluster?
- [ ] Q14. What causes cold starts for model servers, and how do you reduce them?
- [ ] Q15. When does serverless GPU inference make sense?
- [ ] Q16. How do you serve an LLM from multiple regions?
- [ ] Q17. Throughput or latency: how do you tune a self-hosted server?

**[Releases](../08-deployment.md#releases)**

- [ ] Q18. How do you version models in production?
- [ ] Q19. What is shadow traffic, and what does it catch?
- [ ] Q20. Design a canary release for a new model version. ★
- [ ] Q21. A new model version is live and complaints rise. What do you do?

**[Monitoring and cost](../08-deployment.md#monitoring-and-cost)**

- [ ] Q22. What would you monitor for a self-hosted LLM service?
- [ ] Q23. How do you define latency SLOs for an LLM product?
- [ ] Q24. How do you detect drift in an LLM application?
- [ ] Q25. Your GPU bill is high. Where do you look?
- [ ] Q26. What should a cost dashboard for an LLM platform show?

**[Energy and power](../08-deployment.md#energy-and-power)**

- [ ] Q27. How much energy does one LLM request use, and what decides it?
- [ ] Q28. Data centres are short of power. How does that change how you serve models?

**[Model pinning](../08-deployment.md#model-pinning)**

- [ ] Q29. Alias or pinned model ID in production: which do you use, and why? ★
- [ ] Q30. Your pinned model retires in 60 days. What's your plan?
- [ ] Q31. You pinned the model, but outputs changed anyway. Why?

**[Adapters and hardware](../08-deployment.md#adapters-and-hardware)**

- [ ] Q32. How do you serve many fine-tuned variants of one model? **new**
- [ ] Q33. How would you choose a GPU, and how many, for serving a model? **new**

## 6. Mini mock

- [ ] Five random questions from topics 1–8. Aim for four answered well
- [ ] One design question from the [list](../STUDY_GUIDE.md#revision-and-mock-interviews)

## 7. Build project

- [ ] [Serve an open model and measure cost per 1,000 requests](../08-deployment.md#813-build-project). Build the smallest version that works and measure one thing

## 8. Close the week

- [ ] [Exercise 3](../08-deployment.md#exercises), aloud in 15 minutes: Design: self-host or API for a classification job
- [ ] The [check questions](../08-deployment.md#how-to-check-understanding), aloud
- [ ] Add anything you couldn't answer to your revision list

## If you only have three hours

Watch the first video, read [8.3 Key concepts](../08-deployment.md#83-key-concepts) and [the hardest idea](../08-deployment.md#the-hardest-idea-explained), then answer Q1, Q5, Q6, Q9, Q20, Q29 and the check questions.

---

[← Week 7](07-ai-security.md) · [All study guides](README.md) · [Week 9 →](09-fine-tuning.md)
