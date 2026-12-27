# Study guide, week 9: Fine-tuning

**8–14 March 2027** · [Topic file](../09-fine-tuning.md) · [All study guides](README.md) · [Dated plan](../STUDY_GUIDE.md#dated-plan-11-january-to-11-april-2027)

By Sunday you should be able to:

- say when prompting or RAG beats fine-tuning
- explain what LoRA trains and count its parameters
- compare RLHF and DPO in plain words
- describe how an RL environment can be gamed

This is the longest topic (42 questions), so split session 5 over two days: Friday and Sunday. The build project needs a rented GPU.

## The week in 7–10 AM mornings

| Day | Session | Time |
| --- | --- | --- |
| Mon | [1. Concepts](#1-concepts) | 2 h |
| Tue | [2. Depth and videos](#2-depth-and-videos) | up to 3 h |
| Wed | [3. MOOC part](#3-mooc-part) | 2 h |
| Thu | [4. Code and exercises](#4-code-and-exercises) | 2.5 h |
| Fri | [5. Questions](#5-questions), first half, [6. Revision and practice](#6-revision-and-practice) | 2 h |
| Sat | [7. Build project](#7-build-project) | 3 h |
| Sun | [5. Questions](#5-questions), second half, then [8. Close the week](#8-close-the-week) | 1.5 h |

The time left in each morning is for catching up and for questions you marked ✗.

## 1. Concepts

- [ ] Watch first: [Edward Hu: What is LoRA](https://www.youtube.com/watch?v=DhRoTONcyZE) (7 min)
- [ ] Cover the "What is true" column of [Common misconceptions](../09-fine-tuning.md#common-misconceptions) and answer each one
- [ ] Read [9.1 Prompting, RAG or fine-tuning](../09-fine-tuning.md#91-prompting-rag-or-fine-tuning)
- [ ] Read [9.3 Key concepts](../09-fine-tuning.md#93-key-concepts). Write down each term you can't explain in one sentence
- [ ] Watch the lesson video: [Fine-Tuning Explained: LoRA, QLoRA, DPO, and When You Don't Need Them](https://youtu.be/dJKAY3pOVkw) (34 min)

## 2. Depth and videos

- [ ] Read [the hardest idea](../09-fine-tuning.md#the-hardest-idea-explained): "What LoRA trains, and why a tiny fraction of the parameters is enough"
- [ ] Read [9.2 The fine-tuning methods](../09-fine-tuning.md#92-the-fine-tuning-methods)
- [ ] Read [9.4 LoRA and QLoRA](../09-fine-tuning.md#94-lora-and-qlora)
- [ ] Read [9.5 Data, including synthetic data](../09-fine-tuning.md#95-data-including-synthetic-data)
- [ ] Read [9.6 Preference tuning: RLHF, DPO and related methods](../09-fine-tuning.md#96-preference-tuning-rlhf-dpo-and-related-methods)
- [ ] Read [9.7 Evaluating and serving a fine-tuned model](../09-fine-tuning.md#97-evaluating-and-serving-a-fine-tuned-model)
- [ ] Read [9.8 AI that helps build AI](../09-fine-tuning.md#98-ai-that-helps-build-ai)
- [ ] Read [9.9 RL environments](../09-fine-tuning.md#99-rl-environments)
- [ ] Videos: LoRA and QLoRA explained (15 min); StatQuest, RLHF (18 min); Luis Serrano, DPO (21 min); Will Brown, [RL environments at scale](https://www.youtube.com/watch?v=_IzZWeuTx7I) (19 min). Links are in [Read and watch](../09-fine-tuning.md#910-read-and-watch)

## 3. MOOC part

- [ ] [Generative AI with LLMs (fine-tuning and RLHF), or HF Deep RL unit 8 part 1](../09-fine-tuning.md#moocs-full-online-courses) (about 2 h). Lecture details are in the [MOOC plan](../STUDY_GUIDE.md#moocs-weekly-parts-and-full-courses)

## 4. Code and exercises

Run each script, compare your output with the page, change one parameter and predict the result first.

- [ ] [9.12.1 Synthetic data with quality checks](../09-fine-tuning.md#9121-synthetic-data-with-quality-checks)
- [ ] [9.12.2 Full fine-tuning, LoRA and QLoRA](../09-fine-tuning.md#9122-full-fine-tuning-lora-and-qlora)
- [ ] [9.12.3 DPO after SFT](../09-fine-tuning.md#9123-dpo-after-sft)
- [ ] [9.12.4 Fine-tuning memory](../09-fine-tuning.md#9124-fine-tuning-memory)
- [ ] [9.12.5 Tests](../09-fine-tuning.md#9125-tests)
- [ ] [9.12.6 The same with PEFT and TRL](../09-fine-tuning.md#9126-the-same-with-peft-and-trl)
- [ ] [9.12.7 Flagging accounts that look like a distillation campaign](../09-fine-tuning.md#9127-flagging-accounts-that-look-like-a-distillation-campaign)
- [ ] [9.12.8 A model that improves on its own checked solutions](../09-fine-tuning.md#9128-a-model-that-improves-on-its-own-checked-solutions)
- [ ] [9.12.9 Optimizing against a biased judge](../09-fine-tuning.md#9129-optimizing-against-a-biased-judge)
- [ ] [9.12.10 Model collapse over 10 generations](../09-fine-tuning.md#91210-model-collapse-over-10-generations)
- [ ] [9.12.11 An automated research loop](../09-fine-tuning.md#91211-an-automated-research-loop)
- [ ] [9.12.12 Tests for 9.12.8–9.12.11](../09-fine-tuning.md#91212-tests-for-912891211)
- [ ] [9.12.13 An RL environment for a text-to-SQL agent](../09-fine-tuning.md#91213-an-rl-environment-for-a-text-to-sql-agent)
- [ ] [9.12.14 GRPO and task difficulty](../09-fine-tuning.md#91214-grpo-and-task-difficulty)
- [ ] [9.12.15 Tests for 9.12.13–9.12.14](../09-fine-tuning.md#91215-tests-for-9121391214)
- [ ] [9.12.16 Natural gradient in two units](../09-fine-tuning.md#91216-natural-gradient-in-two-units) (optional)
- [ ] Run `pytest -q` in `code/09_finetuning`
- [ ] [Exercise 1](../09-fine-tuning.md#exercises): By hand: count LoRA's parameters and memory
- [ ] [Exercise 2](../09-fine-tuning.md#exercises): Change a script: make the judge less biased

## 5. Questions

Answer aloud before you open each one, and mark it ✓, partly or ✗. **★** marks a checkpoint question; do these first, then the ones marked **new**. If you run out of time, leave the rest for revision.

**[When to fine-tune](../09-fine-tuning.md#when-to-fine-tune)**

- [ ] Q1. When do you fine-tune instead of using RAG or prompting? ★
- [ ] Q2. Can you teach a model new facts by fine-tuning?
- [ ] Q3. What does fine-tuning a small model buy you, and what does it cost?
- [ ] Q4. How many examples do you need?

**[LoRA and QLoRA](../09-fine-tuning.md#lora-and-qlora)**

- [ ] Q5. Explain LoRA. ★
- [ ] Q6. How do you choose LoRA's rank, alpha, target layers and learning rate?
- [ ] Q7. LoRA or full fine-tuning?
- [ ] Q8. What does QLoRA add on top of LoRA?
- [ ] Q9. What is NF4, and why not evenly spaced 4-bit levels?
- [ ] Q10. How much GPU memory does it take to fine-tune an 8B model? ★

**[Data](../09-fine-tuning.md#data)**

- [ ] Q11. How do you prepare data for supervised fine-tuning?
- [ ] Q12. Why mask the prompt tokens in the loss?
- [ ] Q13. How do you generate synthetic training data, and what can go wrong?
- [ ] Q14. How do you detect overlap between training and eval data?
- [ ] Q15. What is distillation, and when would you use it?

**[Preference tuning](../09-fine-tuning.md#preference-tuning)**

- [ ] Q16. Explain RLHF.
- [ ] Q17. How does DPO work, and why is it popular? ★
- [ ] Q18. What does β control in DPO?
- [ ] Q19. If you have preference pairs, why not just fine-tune on the chosen responses?
- [ ] Q20. What are KTO, ORPO and GRPO?

**[Evaluation and operations](../09-fine-tuning.md#evaluation-and-operations)**

- [ ] Q21. How do you evaluate a fine-tuned model?
- [ ] Q22. What is catastrophic forgetting, and how do you limit it?
- [ ] Q23. Can fine-tuning hurt a model's safety behaviour?
- [ ] Q24. How do you serve many fine-tuned variants efficiently?
- [ ] Q25. The base model you fine-tuned gets a new version. What do you do?

**[Distillation disputes](../09-fine-tuning.md#distillation-disputes)**

- [ ] Q26. Where is the line between legitimate and illicit distillation?
- [ ] Q27. You run an LLM API. How would you detect accounts collecting outputs for distillation?

**[AI that helps build AI](../09-fine-tuning.md#ai-that-helps-build-ai)**

- [ ] Q28. What is RLAIF, and how does Constitutional AI use it?
- [ ] Q29. Why is a verifier a better training signal than an LLM judge, and what do you do without one?
- [ ] Q30. What is reward overoptimization, and how do you detect and limit it?
- [ ] Q31. What is model collapse, and how do you avoid it?
- [ ] Q32. How would you set up an agent to run ML experiments for your team?
- [ ] Q33. Labs say AI now writes most of their code. Has recursive self-improvement started?

**[RL environments](../09-fine-tuning.md#rl-environments)**

- [ ] Q34. What are the parts of an RL environment for an LLM agent?
- [ ] Q35. How does an RL environment differ from an eval harness?
- [ ] Q36. Why does task difficulty matter for GRPO, and how do you filter tasks? ★
- [ ] Q37. How do models reward-hack coding environments, and how do you harden one?
- [ ] Q38. Outcome, process or rubric rewards: when do you use each?
- [ ] Q39. Design an RL environment for a text-to-SQL agent.
- [ ] Q40. When is it worth building an environment and running RL instead of SFT or prompting?

**[Hosted options and debugging](../09-fine-tuning.md#hosted-options-and-debugging)**

- [ ] Q41. Which hosted fine-tuning options are there at the end of 2026, and what do you check before using one? **new**
- [ ] Q42. A fine-tuned model works in your notebook but gives poor output in production. What do you check? **new**

**[Optimization theory](../09-fine-tuning.md#optimization-theory)**

- [ ] Q43. What is natural gradient descent, and why is it rarely used directly? **new**, optional

## 6. Revision and practice

- [ ] Answer again last week's questions marked partly or ✗ (30 min)
- [ ] 8–10 questions from the [practice sets](../09-fine-tuning.md#practice-questions-online) (30 min)

## 7. Build project

- [ ] [Fine-tune a small model for one task and compare with prompting](../09-fine-tuning.md#913-build-project). Build the smallest version that works and measure one thing

## 8. Close the week

- [ ] [Exercise 3](../09-fine-tuning.md#exercises), aloud in 15 minutes: Design: weekly KPI commentary in the house style
- [ ] The [check questions](../09-fine-tuning.md#how-to-check-understanding), aloud
- [ ] Add anything you couldn't answer to your revision list

## If you only have three hours

Watch the first video, read [9.3 Key concepts](../09-fine-tuning.md#93-key-concepts) and [the hardest idea](../09-fine-tuning.md#the-hardest-idea-explained), then answer Q1, Q5, Q10, Q17, Q36 and the check questions.

---

[← Week 8](08-deployment.md) · [All study guides](README.md) · [Week 10 →](10-backend.md)
