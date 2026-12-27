# Study guide, week 4: Evals

**1–7 February 2027** · [Topic file](../04-evals.md) · [All study guides](README.md) · [Dated plan](../STUDY_GUIDE.md#dated-plan-11-january-to-11-april-2027)

By Sunday you should be able to:

- start from error analysis before choosing a metric
- validate an LLM judge with TPR and TNR, and correct its pass rate
- say how many cases you need to detect a given gain
- say when old logs can answer a question and when you need an A/B test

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

- [ ] Watch first: [Hamel Husain: AI eval concepts in 15 minutes](https://www.youtube.com/watch?v=3rlYBCDK0K4) (14 min)
- [ ] Cover the "What is true" column of [Common misconceptions](../04-evals.md#common-misconceptions) and answer each one
- [ ] Read [4.1 The eval loop](../04-evals.md#41-the-eval-loop)
- [ ] Read [4.3 Key concepts](../04-evals.md#43-key-concepts). Write down each term you can't explain in one sentence
- [ ] Watch the lesson video: [LLM Evals Explained: Test Sets, LLM Judges, Statistics, RAG and Agent Evals](https://youtu.be/ICwgSHPL8eU) (32 min)

## 2. Depth and videos

- [ ] Read [the hardest idea](../04-evals.md#the-hardest-idea-explained): "The judge is a measuring instrument, and its errors change your numbers"
- [ ] Read [4.2 Graders and types of evals](../04-evals.md#42-graders-and-types-of-evals)
- [ ] Read [4.4 Core formulas](../04-evals.md#44-core-formulas)
- [ ] Read [4.5 RAG and agent metrics](../04-evals.md#45-rag-and-agent-metrics)
- [ ] Videos: Hamel Husain, error analysis (12 min) and common mistakes (28 min); IBM, LLM as a judge (6 min). Links are in [Read and watch](../04-evals.md#46-read-and-watch)

## 3. MOOC part

- [ ] [LLM Zoomcamp module 4, part 2; Agentic AI module 4](../04-evals.md#moocs-full-online-courses) (about 2 h). Lecture details are in the [MOOC plan](../STUDY_GUIDE.md#moocs-weekly-parts-and-full-courses)

## 4. Code and exercises

Run each script, compare your output with the page, change one parameter and predict the result first.

- [ ] [4.8.1 Statistics for eval results](../04-evals.md#481-statistics-for-eval-results)
- [ ] [4.8.2 An LLM judge validated against human labels](../04-evals.md#482-an-llm-judge-validated-against-human-labels)
- [ ] [4.8.3 A regression gate in pytest](../04-evals.md#483-a-regression-gate-in-pytest)
- [ ] [4.8.4 Grading an agent over repeated trials](../04-evals.md#484-grading-an-agent-over-repeated-trials)
- [ ] [4.8.5 Estimating a new policy from logs](../04-evals.md#485-estimating-a-new-policy-from-logs)
- [ ] Run `pytest -q` in `code/04_evals`
- [ ] [Exercise 1](../04-evals.md#exercises): By hand: is this judge fit to use?
- [ ] [Exercise 2](../04-evals.md#exercises): Change a script: how many cases does it take?

## 5. Questions

Answer aloud before you open each one, and mark it ✓, partly or ✗. **★** marks a checkpoint question; do these first, then the ones marked **new**. If you run out of time, leave the rest for revision.

**[Foundations](../04-evals.md#foundations)**

- [ ] Q1. Why are LLM applications hard to test, and what is an eval?
- [ ] Q2. You're starting a new LLM feature with no eval data. Where do you begin?
- [ ] Q3. What is error analysis, and why do it before choosing metrics? ★
- [ ] Q4. How do you build a golden dataset?
- [ ] Q5. Code-based graders, LLM judges or human review: when do you use each?
- [ ] Q6. Capability vs regression evals, and offline vs online evals: what is the difference?

**[LLM as a judge](../04-evals.md#llm-as-a-judge)**

- [ ] Q7. How do you design an LLM-as-a-judge prompt?
- [ ] Q8. What biases do LLM judges have, and how do you reduce them?
- [ ] Q9. How do you know your LLM judge can be trusted? ★
- [ ] Q10. Why binary pass/fail instead of a 1–5 score?
- [ ] Q11. Pointwise or pairwise judging: when do you use each?
- [ ] Q12. Your judge reports a 90% pass rate on production traffic. What is the real pass rate?

**[RAG, agent and conversation evals](../04-evals.md#rag-agent-and-conversation-evals)**

- [ ] Q13. How do you evaluate a RAG system?
- [ ] Q14. What is faithfulness, how is it measured, and how is it different from correctness?
- [ ] Q15. How do you evaluate an AI agent?
- [ ] Q16. Explain pass@k and pass^k with numbers. ★
- [ ] Q17. How do you evaluate a multi-turn chatbot?

**[Test data and statistics](../04-evals.md#test-data-and-statistics)**

- [ ] Q18. Prompt v2 passes 82% of 200 cases and v1 passes 79%. Do you ship v2? ★
- [ ] Q19. How do you generate synthetic test data that isn't generic?
- [ ] Q20. What are benchmark contamination and saturation, and why aren't public benchmarks enough?

**[Evals in production](../04-evals.md#evals-in-production)**

- [ ] Q21. How do you run evals in CI/CD?
- [ ] Q22. How do you version prompts and track eval results?
- [ ] Q23. How do you evaluate an LLM system in production?
- [ ] Q24. How do you evaluate cost and latency?
- [ ] Q25. What are red-team evals, and how do you run them?

**[Sample size and structured outputs](../04-evals.md#sample-size-and-structured-outputs)**

- [ ] Q26. How many eval cases do you need to detect a 5-point improvement? **new**
- [ ] Q27. How do you evaluate an LLM that extracts structured fields, for example from invoices? **new**

**[Learning from logs](../04-evals.md#learning-from-logs)**

- [ ] Q28. Can you estimate from logs how a new routing or refund policy would have performed, without an A/B test? **new**

## 6. Mini mock

- [ ] Five random questions from topics 1–4. Aim for four answered well
- [ ] One design question from the [list](../STUDY_GUIDE.md#revision-and-mock-interviews)
- [ ] Outside this session, read the case study [GitHub Copilot: testing models before release](../case-studies.md#github-copilot-testing-models-before-release)

## 7. Build project

- [ ] [An eval suite for the week 2 app](../04-evals.md#49-build-project). Build the smallest version that works and measure one thing

## 8. Close the week

- [ ] [Exercise 3](../04-evals.md#exercises), aloud in 15 minutes: Design: replace manual ticket tagging with an LLM
- [ ] The [check questions](../04-evals.md#how-to-check-understanding), aloud
- [ ] Add anything you couldn't answer to your revision list

## If you only have three hours

Watch the first video, read [4.3 Key concepts](../04-evals.md#43-key-concepts) and [the hardest idea](../04-evals.md#the-hardest-idea-explained), then answer Q3, Q9, Q16, Q18 and the check questions.

---

[← Week 3](03-ai-agents-memory-and-mcp.md) · [All study guides](README.md) · [Week 5 →](05-design-patterns.md)
