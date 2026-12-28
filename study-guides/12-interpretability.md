# Study guide, week 12: Interpretability

**29 March–4 April 2027** · [Topic file](../12-interpretability.md) · [All study guides](README.md) · [Dated plan](../STUDY_GUIDE.md#dated-plan-11-january-to-11-april-2027)

By Sunday you should be able to:

- explain a tabular model with SHAP and say what SHAP does not show
- separate "the model contains this information" from "the model uses it"
- describe activation patching and sparse autoencoders in plain words
- say how far a model's written reasoning can be trusted

Code 12.11.4–12.11.7 downloads GPT-2 small (about 500 MB) on first run.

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

- [ ] Watch first: [Anthropic: What is interpretability?](https://www.youtube.com/watch?v=TxhhMTOTMDg) (4 min)
- [ ] Cover the "What is true" column of [Common misconceptions](../12-interpretability.md#common-misconceptions) and answer each one
- [ ] Read [12.1 What interpretability is for](../12-interpretability.md#121-what-interpretability-is-for)
- [ ] Read [12.2 Key concepts](../12-interpretability.md#122-key-concepts). Write down each term you can't explain in one sentence
- [ ] Watch the lesson video: [Interpretability, Tested: SHAP, Logit Lens, Probes, Steering, Patching, Sparse Autoencoders](https://youtu.be/ZNeUSmJ6Vyo) (34 min)

## 2. Depth and videos

- [ ] Read [the hardest idea](../12-interpretability.md#the-hardest-idea-explained): "The difference between finding information in a model and showing the model uses it"
- [ ] Read [12.3 Explaining tabular models](../12-interpretability.md#123-explaining-tabular-models)
- [ ] Read [12.4 Attribution and attention in neural networks](../12-interpretability.md#124-attribution-and-attention-in-neural-networks)
- [ ] Read [12.5 Probes and steering vectors](../12-interpretability.md#125-probes-and-steering-vectors)
- [ ] Read [12.6 Mechanistic interpretability](../12-interpretability.md#126-mechanistic-interpretability)
- [ ] Read [12.7 Chain of thought and self-reports](../12-interpretability.md#127-chain-of-thought-and-self-reports)
- [ ] Read [12.8 Interpretability in practice, 2023–2026](../12-interpretability.md#128-interpretability-in-practice-20232026)
- [ ] Videos: 3Blue1Brown, How might LLMs store facts (23 min); Welch Labs, The Dark Matter of AI (24 min); A Data Odyssey, SHAP values (7 min); Anthropic, Tracing the thoughts of an LLM (3 min). Links are in [Read and watch](../12-interpretability.md#129-read-and-watch)

## 3. MOOC part

- [ ] [Kaggle Learn: Machine Learning Explainability, then the first ARENA chapter 1 notebook](../12-interpretability.md#moocs-full-online-courses) (about 2 h). Lecture details are in the [MOOC plan](../STUDY_GUIDE.md#moocs-weekly-parts-and-full-courses)

## 4. Code and exercises

Run each script, compare your output with the page, change one parameter and predict the result first.

- [ ] [12.11.1 Shapley values and permutation importance](../12-interpretability.md#12111-shapley-values-and-permutation-importance)
- [ ] [12.11.2 A toy model of superposition](../12-interpretability.md#12112-a-toy-model-of-superposition)
- [ ] [12.11.3 Sparse autoencoders on known features](../12-interpretability.md#12113-sparse-autoencoders-on-known-features)
- [ ] [12.11.4 Logit lens and integrated gradients in GPT-2](../12-interpretability.md#12114-logit-lens-and-integrated-gradients-in-gpt-2)
- [ ] [12.11.5 Activation patching on indirect object identification](../12-interpretability.md#12115-activation-patching-on-indirect-object-identification)
- [ ] [12.11.6 Induction heads](../12-interpretability.md#12116-induction-heads)
- [ ] [12.11.7 Probes and a steering vector in GPT-2](../12-interpretability.md#12117-probes-and-a-steering-vector-in-gpt-2)
- [ ] [12.11.8 A chain-of-thought faithfulness test](../12-interpretability.md#12118-a-chain-of-thought-faithfulness-test)
- [ ] [12.11.9 Tests for 12.11.1–12.11.8](../12-interpretability.md#12119-tests-for-1211112118)
- [ ] Run `pytest -q` in `code/12_interpretability`
- [ ] [Exercise 1](../12-interpretability.md#exercises): By hand: Shapley values with an interaction
- [ ] [Exercise 2](../12-interpretability.md#exercises): Change a script: how close a copy hides a feature

## 5. Questions

Answer aloud before you open each one, and mark it ✓, partly or ✗. **★** marks a checkpoint question; do these first, then the ones marked **new**. If you run out of time, leave the rest for revision.

**[Foundations](../12-interpretability.md#foundations)**

- [ ] Q1. What is the difference between interpretability and explainability, and between a faithful and a plausible explanation?
- [ ] Q2. Name the main families of interpretability methods and when you would use each.
- [ ] Q3. A probe finds that layer 10 encodes whether a statement is true. What can you conclude? ★
- [ ] Q4. Why are neurons a poor unit for interpreting language models?
- [ ] Q5. Why should an AI engineer who does not do research care about interpretability?

**[Explaining tabular models](../12-interpretability.md#explaining-tabular-models)**

- [ ] Q6. Explain Shapley values and SHAP. What properties make them attractive?
- [ ] Q7. A stakeholder asks which features drive your gradient-boosted model. Compare built-in importance, permutation importance and SHAP. ★
- [ ] Q8. What is the difference between interventional and conditional SHAP?
- [ ] Q9. A regulator asks you to explain why a credit application was declined. What do you provide, and what are the pitfalls?
- [ ] Q10. When would you choose an interpretable-by-design model over a black box with explanations?

**[Probes, steering and attribution for LLMs](../12-interpretability.md#probes-steering-and-attribution-for-llms)**

- [ ] Q11. Why are attention weights not an explanation of what the model used?
- [ ] Q12. Explain integrated gradients. What is the role of the baseline?
- [ ] Q13. How do steering vectors work, and what are their limits?
- [ ] Q14. What did the "refusal is mediated by a single direction" result show, and why does it matter for open-weight models?
- [ ] Q15. What is the logit lens and what are its limitations?
- [ ] Q16. How could you use interpretability to detect hallucinations or jailbreaks in production?

**[Mechanistic interpretability](../12-interpretability.md#mechanistic-interpretability)**

- [ ] Q17. Explain activation patching. How do you design a patching experiment? ★
- [ ] Q18. Describe the IOI circuit in GPT-2 small.
- [ ] Q19. What are induction heads and why are they important?
- [ ] Q20. Explain superposition with the toy model.
- [ ] Q21. How does a sparse autoencoder work, and how do you evaluate one? ★
- [ ] Q22. What are the main criticisms of sparse autoencoders?
- [ ] Q23. What are attribution graphs, and what did they show about Claude 3.5 Haiku?

**[Reasoning, auditing and current practice](../12-interpretability.md#reasoning-auditing-and-current-practice)**

- [ ] Q24. Is a reasoning model's chain of thought a faithful explanation of its answer? How would you test it? ★
- [ ] Q25. What is chain-of-thought monitorability and why do safety researchers worry it could be lost?
- [ ] Q26. How do AI labs use interpretability before releasing a model?
- [ ] Q27. Anthropic set a goal that interpretability can reliably detect most model problems by 2027. Where does the field stand?
- [ ] Q28. You suspect a fine-tuned open model learned a shortcut. How would you investigate it?

**[Explanations for decisions](../12-interpretability.md#explanations-for-decisions)**

- [ ] Q29. SHAP shows that "number of support tickets" is the top driver of churn in your model. A manager wants to cut tickets to cut churn. What do you say? **new**
- [ ] Q30. Your team uses a closed-API LLM to route support tickets. A stakeholder asks why a ticket went to the wrong queue. How do you explain the model's decisions? **new**

## 6. Mini mock

- [ ] Five random questions from topics 5–12. Aim for four answered well
- [ ] One design question from the [list](../STUDY_GUIDE.md#revision-and-mock-interviews)

## 7. Build project

- [ ] [Find and test a mechanism in an open model, then use it](../12-interpretability.md#1212-build-project). Build the smallest version that works and measure one thing

## 8. Close the week

- [ ] [Exercise 3](../12-interpretability.md#exercises), aloud in 15 minutes: Design: is the screening model using a protected attribute?
- [ ] The [check questions](../12-interpretability.md#how-to-check-understanding), aloud
- [ ] Add anything you couldn't answer to your revision list

## If you only have three hours

Watch the first video, read [12.2 Key concepts](../12-interpretability.md#122-key-concepts) and [the hardest idea](../12-interpretability.md#the-hardest-idea-explained), then answer Q3, Q7, Q17, Q21, Q24 and the check questions.

---

[← Week 11](11-frameworks.md) · [All study guides](README.md) · [Week 13: revision](../STUDY_GUIDE.md#revision-and-mock-interviews)
