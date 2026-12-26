# Case studies: 12 published AI systems

Twelve companies have written about an AI system or practice they use. This page records what each post claims, who measured it and what it leaves out, so you can use one as evidence in an interview answer without overstating it.

[← Back to contents](README.md) · Design questions: [6. AI system design](06-ai-system-design.md) · Plan: [Study guide](STUDY_GUIDE.md)

## Contents

- [How the claims are labelled](#how-the-claims-are-labelled)
- [Comparison of the 12 cases](#comparison-of-the-12-cases)
- [Full entries](#full-entries)
  - [Uber QueryGPT: text-to-SQL](#uber-querygpt-text-to-sql)
  - [DoorDash: guardrails for a support chatbot](#doordash-guardrails-for-a-support-chatbot)
  - [GitHub Copilot: testing models before release](#github-copilot-testing-models-before-release)
  - [Notion: cheaper vector search](#notion-cheaper-vector-search)
  - [Stripe Minions: coding agents without approval prompts](#stripe-minions-coding-agents-without-approval-prompts)
  - [Anthropic and Cognition: one agent or several](#anthropic-and-cognition-one-agent-or-several)
- [Short entries](#short-entries)
  - [Manus: keep the prompt prefix stable](#manus-keep-the-prompt-prefix-stable)
  - [Dropbox Dash: fewer tools](#dropbox-dash-fewer-tools)
  - [Meta: the Agents Rule of Two](#meta-the-agents-rule-of-two)
  - [Airbnb: a test migration with LLMs](#airbnb-a-test-migration-with-llms)
  - [OpenAI: a codebase written by agents](#openai-a-codebase-written-by-agents)
- [How to use a case in an interview answer](#how-to-use-a-case-in-an-interview-answer)

## How the claims are labelled

Every figure was checked against the company's own post on 23 Dec 2026. All the results are self-reported; none of the posts cites an outside audit. The labels say what kind of claim it is:

- **Measured:** the company says it counted or tested this. The method may still be missing.
- **Estimate:** a projection, or a comparison with work that was never done.
- **Opinion:** advice from experience, with no measurement given.

The posts are dated because the systems keep changing. Say "in its September 2024 post, Uber described", not "Uber does".

## Comparison of the 12 cases

| Case | Post date | Main idea | Reported result | Kind of claim | Helps answer |
| --- | --- | --- | --- | --- | --- |
| [Uber](#uber-querygpt-text-to-sql) | 19 Sep 2024 | Narrow the domain, tables and columns before writing SQL | About 10 minutes to 3 per query; 78% of users say it saves time | Estimate; user feedback | [Topic 6 Q28](06-ai-system-design.md#analytics-designs) |
| [DoorDash](#doordash-guardrails-for-a-support-chatbot) | 17 Sep 2024 | Cheap check on every reply, LLM check only when that fails | 90% fewer hallucinations, 99% fewer severe compliance issues | Measured, no baseline or method | [Topic 5 Q9, Q11](05-design-patterns.md#guardrails-and-defensive-ux) |
| [GitHub](#github-copilot-testing-models-before-release) | 17 Jan 2025 | Break working repositories and see if the model repairs them | More than 4,000 offline tests; no scores published | Description of practice | [Topic 4 Q21](04-evals.md#evals-in-production) |
| [Notion](#notion-cheaper-vector-search) | 19 Feb 2026 | Re-embed only what changed; pay for usage | 10x scale at 90% lower cost over two years | Measured, except one projected step | [Topic 2 Q20](02-rag-and-retrieval-metrics.md#advanced-and-production) |
| [Stripe](#stripe-minions-coding-agents-without-approval-prompts) | 9 and 19 Feb 2026 | Isolated machines; fixed steps in code around agent steps | More than 1,300 agent-written pull requests merged a week, all reviewed by people | Measured | [Topic 7 Q18](07-ai-security.md#agents-and-mcp) |
| [Anthropic](#anthropic-and-cognition-one-agent-or-several) | 13 Jun 2025 | A lead agent with parallel research sub-agents | 90.2% better than one agent on an internal research eval, at about 15x the tokens of chat | Measured, internal eval | [Topic 3 Q7](03-ai-agents-memory-and-mcp.md#multi-agent-systems-and-protocols) |
| [Cognition](#anthropic-and-cognition-one-agent-or-several) | 12 Jun 2025, revised 22 Apr 2026 | Share context; let one agent do the writing | Its review agent finds about 2 bugs per pull request (2026 post) | Opinion; one measured figure | [Topic 3 Q7](03-ai-agents-memory-and-mcp.md#multi-agent-systems-and-protocols) |
| [Manus](#manus-keep-the-prompt-prefix-stable) | 18 Jul 2025 | Stable prompt prefix, append-only context | No before-and-after result | Opinion | [Topic 5 Q6](05-design-patterns.md#caching) |
| [Dropbox](#dropbox-dash-fewer-tools) | 17 Nov 2025 | One search tool instead of one per app | No numbers | Opinion | [Topic 3 Q6](03-ai-agents-memory-and-mcp.md#design) |
| [Meta](#meta-the-agents-rule-of-two) | 31 Oct 2025 | At most two of three risky properties per session | No numbers; it is a design rule | Opinion | [Topic 7 Q3](07-ai-security.md#prompt-injection) |
| [Airbnb](#airbnb-a-test-migration-with-llms) | 1 Apr 2025 | Validate each step, retry with the errors | Nearly 3,500 test files in 6 weeks, against an estimated 1.5 years by hand | Measured; the 1.5 years is an estimate | [Topic 6 Q19](06-ai-system-design.md#batch-queues-and-long-running-work) |
| [OpenAI](#openai-a-codebase-written-by-agents) | 11 Feb 2026 | Short instruction file; rules enforced by linters | About a million lines in five months, in about a tenth of the time | Line count measured; time saved is an estimate | Coding-agent questions |

## Full entries

### Uber QueryGPT: text-to-SQL

Source: [QueryGPT, Uber Engineering](https://www.uber.com/blog/query-gpt/), 19 Sep 2024. Use it for [topic 6 Q28](06-ai-system-design.md#analytics-designs).

**Problem.** Uber's data platform ran about 1.2 million interactive queries a month, and Operations wrote about 36% of them. An author had to find the right tables before writing any SQL.

**What they built**
- **First version (May 2023 hackathon):** one retrieval step fetched 3 tables and 7 sample queries by similarity and put them in the prompt. Accuracy fell as more tables were added. A question and a `CREATE TABLE` statement don't look alike, so similarity search between them worked badly.
- **Production version, after 20 or more iterations:**
  1. An intent step maps the question to a workspace, a curated set of tables and sample queries for one business area. There were 12 built-in workspaces, and users could add their own.
  2. A table step proposes tables, and the user confirms or edits them.
  3. A column step removes irrelevant columns. Some tables had over 200 columns and used 40,000 to 60,000 tokens.
  4. The model writes the SQL and an explanation.
- **Evaluation:** real questions from the logs, with manually verified intent, tables and SQL. Uber scores each stage, runs the whole flow end to end, and also runs SQL generation with the correct intent and tables supplied, which shows whether retrieval or generation is at fault.

**Result and who measured it**

| Claim | Kind |
| --- | --- |
| Writing a query goes from about 10 minutes to about 3 | Uber's estimate, introduced with "if we make a conservative estimate" |
| About 300 daily active users in a limited release to some Operations and Support teams | Measured by Uber |
| About 78% say it reduced the time they would have spent | User feedback; survey size not given |
| In five evaluation runs from April 2024 (four in production, one in staging), 61% to 79% of generated queries ran and 39% to 64% returned any rows. The lowest figures, 61% and 39%, are from the one end-to-end run. The highest are from staging | Measured by Uber; shown only in the post's Figure 13 |

**What the post doesn't say.** It never states how often the answer was correct. A query that runs and returns rows can still be wrong, and the similarity score against the reference SQL comes from an LLM. It says invented tables and columns were not solved, and that changes of about 5% between runs are normal. The evaluation scores are five months older than the post.

**60-second answer**

> "Uber published a good example in September 2024, called QueryGPT. The first version retrieved a few similar tables and sample queries and asked the model for SQL. It got less accurate as they added tables. The version they put in production first picks the business area, then the tables, which the user can correct, then drops the columns it doesn't need, and only then writes SQL. They also score each stage separately, so they can tell a wrong table from bad SQL. Uber estimated about ten minutes down to three per query, but that's an estimate. In their April 2024 test runs, between 61 and 79 percent of queries ran at all, and they don't report how many answers were correct. So I'd copy the narrowing steps, and I'd add a check that compares the query's result with a known answer."

### DoorDash: guardrails for a support chatbot

Source: [Path to high-quality LLM-based Dasher support automation, DoorDash](https://careersatdoordash.com/blog/large-language-modules-based-dasher-support-automation/), 17 Sep 2024. Use it for [topic 5 Q9 and Q11](05-design-patterns.md#guardrails-and-defensive-ux).

**Problem.** Delivery drivers ("Dashers") need help during a delivery. The older automated support followed fixed paths and covered few issues. Help articles were hard to search and written only in English. An LLM could answer from the articles, but it sometimes gave confident answers the articles didn't support.

**What they built**
- **Retrieval:** summarise the conversation into one issue, find similar past cases, and give the model the articles that resolved them.
- **Two-tier guardrail on each reply:** a cheap in-house check compares the reply with sections of the article by semantic similarity. If that check fails, an LLM evaluator looks at grounding, coherence and policy compliance. A reply that still fails can be regenerated or handed to a person. A more elaborate guardrail was tried first and was too slow and expensive.
- **Quality monitoring away from the live reply:** an LLM judge covers retrieval, accuracy, language, coherence and relevance, and people review random transcripts to calibrate it.
- **Regression tests:** any prompt change triggers a test suite, and a failing prompt is blocked.

**Result and who measured it.** DoorDash says the guardrail cut hallucinations by 90% and potentially severe compliance issues by 99%, and that the chatbot helps thousands of Dashers a day.

**What the post doesn't say.** It gives no starting rate, sample size, time period or definition of a hallucination, so a 90% cut could be from 10% to 1% or from 1% to 0.1%. It gives no latency figure, no share of replies reaching the second tier, and no count of good replies blocked. It does name latency as a notable drawback. One limit follows from the design: a reply can be very similar to an article and still get a number or a "not" wrong, and the first check may pass it.

**60-second answer**

> "I'd put the check between the model and the user, and make it cheap for most replies. DoorDash described this in September 2024 for its driver support chatbot. Each reply is first compared with the help article using text similarity. Only replies that fail go to an LLM, which checks whether the article supports them and whether they follow policy. Replies that still fail are regenerated or go to a person. They'd tried a heavier guardrail before and found it too slow and too expensive. DoorDash reports 90 percent fewer hallucinations, but gives no baseline, so I wouldn't promise that number. Similarity can also miss a wrong amount or a missing 'not', so I'd add exact checks for numbers and dates, and send a random sample of passed replies to human review to measure what gets through."

### GitHub Copilot: testing models before release

Source: [How we evaluate AI models and LLMs for GitHub Copilot, GitHub](https://blog.github.com/ai-and-ml/generative-ai/how-we-evaluate-models-for-github-copilot/), 17 Jan 2025. Use it for [topic 4 Q21](04-evals.md#evals-in-production), and for its judge audit [topic 4 Q9](04-evals.md#llm-as-a-judge).

**Problem.** New models arrive often, and a newer one isn't always better for a particular product. GitHub needed to test a model, or any other major change, before it reached users.

**What they built**
- **More than 4,000 offline tests**, most of them in the automated CI pipeline. They run before any change to production. GitHub also runs its tests against the production models every day to catch degradation.
- **Repair tasks:** about 100 containerised repositories that pass their tests are modified so that tests fail. The model has to make them pass again. GitHub records the share of unit tests passed and how close the result is to the original code.
- **Chat questions:** more than 1,000 technical questions. Simple ones are graded by code. Another LLM grades the complex ones, and GitHub routinely audits that LLM's output.
- **Live internal tests:** some GitHub employees are switched to the new model, like a canary release.
- **A proxy server** lets the team change the model behind code completion without changing the product.

**Result and who measured it.** The post describes a process. The counts are GitHub's own, and it publishes no model scores.

**What the post doesn't say.** It gives no pass thresholds, no weights between quality, latency and tokens, and no rate of agreement between the LLM judge and people. It warns that metrics can mislead: higher latency can raise the acceptance rate because users see fewer suggestions. Don't describe the 4,000 as unit tests of Copilot's own code, or as tests used mainly to compare models.

**60-second answer**

> "I'd decide with my own tasks before looking at public benchmarks. GitHub described how it does this for Copilot in January 2025. They take about a hundred repositories that pass their tests, break them, and see whether the model can repair them. Code can grade that. For chat they have over a thousand technical questions, and an LLM grades the hard ones, with people auditing that grader. In total it's more than four thousand offline tests, run before any production change, and they run tests daily against the models already live. Then some employees use the new model before customers do. One point I'd borrow is not trusting a single metric: they note that a slower model can show a higher acceptance rate because people see fewer suggestions. I'd agree on the decision rule, including latency and cost limits, before running the comparison."

### Notion: cheaper vector search

Source: [Two years of vector search at Notion, Notion](https://www.notion.com/blog/two-years-of-vector-search-at-notion), 19 Feb 2026. Use it for [topic 2 Q20](02-rag-and-retrieval-metrics.md#advanced-and-production).

**Problem.** Notion launched its AI question-answering feature in November 2023, with a waitlist of millions of workspaces. The indexes were almost full after a month. The vector database charged for uptime, so buying spare capacity was expensive.

**What they built, in order**

| Change | Reported effect | What the percentage refers to |
| --- | --- | --- |
| May 2024: move to a serverless vector database that charges for usage | 50% lower | Database cost, from peak usage |
| Late 2024 to January 2025: move to turbopuffer, re-index everything and change the embedding model | 60% lower; 35% lower; median query latency from 70–100 ms to 50–70 ms | Search engine spend; AWS EMR compute |
| July 2025: store one hash of each text span and one of its metadata, and process only what changed | 70% lower | Volume of data processed |
| From July 2025: run open-source embedding models on Ray | 90% or more, **expected** | Embedding infrastructure cost; still rolling out in the post |

A metadata-only edit, such as a permission change, now updates the stored record and skips embedding.

**Result and who measured it.** Notion reports 10x scale at 90% lower cost over two years. The figures are its own, and the last row of the table is a projection.

**What the post doesn't say.** It doesn't define "scale" or say whether the 90% is total spend or cost per unit. The step savings have different bases, so multiplying them doesn't reproduce the 90%. It gives no dollar amounts beyond "millions", and it reports no search quality before and after the new embedding model.

**60-second answer**

> "I'd start by finding out what we recompute without needing to. Notion wrote about this in February 2026. Any edit to a page, even one character, used to re-embed the whole page. They now keep two hashes for each piece of a page, one for the text and one for the metadata. If the text changed, they re-embed that piece. If only the permissions changed, they update the metadata and skip the embedding. They say that cut data volume by 70 percent. They'd already moved from a database billed by uptime to one billed by usage. Overall they report ten times the scale at 90 percent lower cost, over two years and several changes, so no single step did it. The post doesn't report search quality, so I'd measure recall on a fixed question set before and after each change."

### Stripe Minions: coding agents without approval prompts

Sources: [Minions, part 1, Stripe](https://stripe.dev/blog/minions-stripes-one-shot-end-to-end-coding-agents), 9 Feb 2026, and [part 2](https://stripe.dev/blog/minions-stripes-one-shot-end-to-end-coding-agents-part-2), 19 Feb 2026. Use them for [topic 7 Q18](07-ai-security.md#agents-and-mcp).

**Problem.** Stripe wanted engineers to hand over many small coding tasks at once. The code moves more than $1 trillion a year in payments, so the agent needed room to work without access to anything it could damage.

**What they built**
- **Isolated machines:** each run gets its own development machine, ready in about 10 seconds. It has no real user data, no production services and no arbitrary network access. That isolation is Stripe's reason for running the agent with full permissions and no confirmation prompts.
- **"Blueprints":** workflows in code that mix two kinds of step. An agent implements the task or fixes a failure. Ordinary code runs the linters and pushes the branch, so those steps always happen.
- **Few tools per agent:** the internal MCP server has nearly 500 tools, and minions get a small subset. A separate control framework blocks destructive tool actions.
- **At most two CI rounds:** local lint first, then one full CI run, one chance to fix failures and a second run. After that, a person takes over.

**Result and who measured it.** Stripe counted more than 1,000 merged pull requests a week in part 1 and more than 1,300 in part 2. They contain no human-written code, and people review them.

**What the post doesn't say.** It doesn't give the share of all pull requests, how many runs are abandoned, the cost per run, the review time, or the rate of defects and reverts. A count of merged pull requests shows adoption, not quality.

**60-second answer**

> "I'd limit what the agent can reach, so that approving each step isn't necessary. Stripe explained this in February 2026 for its internal coding agents. Each task runs on its own development machine, with no production access, no real user data and no open network. A mistake stays on that machine, so the agent can run without approval prompts. The workflow is partly fixed: code always runs the linters and the push, and the model handles the implementation. It gets at most two rounds of CI and then a person takes over. Stripe reports over 1,300 merged pull requests a week from it, and people review every one. So the approval still exists, but it comes at the end. They don't publish defect or revert rates, and I'd want those before calling it a success."

### Anthropic and Cognition: one agent or several

Sources: [How we built our multi-agent research system, Anthropic](https://www.anthropic.com/research/multi-agent-research-system), 13 Jun 2025; [Don't Build Multi-Agents, Cognition](https://cognition.com/blog/dont-build-multi-agents), 12 Jun 2025; [Multi-Agents: What's Actually Working, Cognition](https://cognition.com/blog/multi-agents-working), 22 Apr 2026. Use them for [topic 3 Q7](03-ai-agents-memory-and-mcp.md#multi-agent-systems-and-protocols).

**Problem.** Both companies had tasks too large for one context window. The question is whether several agents help or get in each other's way.

**What they built, and what they argue**

| | Anthropic, June 2025 | Cognition, June 2025 | Cognition, April 2026 |
| --- | --- | --- | --- |
| Task | Open-ended research | Writing software | Writing software |
| Design | A lead agent plans and starts 3 to 5 sub-agents in parallel; a separate step adds citations | One agent in one continuous context, with compression for long tasks | One agent writes. Others review with a clean context, advise, or manage pieces of the work |
| Reason | Sub-agents search in separate contexts and return only what matters | Parallel agents make conflicting choices nobody told them about | Extra agents help when they add judgement and the writing stays in one place |

**Result and who measured it**
- **Anthropic:** an Opus 4 lead with Sonnet 4 sub-agents beat a single Opus 4 agent by 90.2% on its internal research eval. Agents used about 4 times the tokens of chat, and multi-agent systems about 15 times. Token use alone explained 80% of the variance in results on BrowseComp, a separate public benchmark.
- **Cognition, 2025:** an argument with examples and no measurements.
- **Cognition, 2026:** its review agent finds an average of 2 bugs per pull request written by its coding agent, and about 58% of them are severe. This is self-reported.

**What the posts don't say.** Anthropic doesn't give the size of the eval, the scores behind the 90.2%, or a comparison in which the single agent gets the same token budget. That matters, because its own analysis says tokens explain most of the difference. Cognition doesn't say who judged the bugs to be real or severe.

**Where they agree.** Anthropic says most coding tasks have fewer parallel parts than research and suit this design less. Cognition's second post says most multi-agent setups in use have read-only sub-agents. The useful test is whether the sub-tasks only read, or whether they write to the same thing.

**60-second answer**

> "I'd start with one agent and add more only when the work splits into independent reading tasks. In June 2025 Anthropic and Cognition published what look like opposite views. Anthropic's research system uses a lead agent with parallel sub-agents, and it beat a single agent by 90 percent on their internal eval, at about 15 times the tokens of a chat. Cognition argued against multi-agent systems for coding, because parallel agents make conflicting decisions. The tasks were different. Research is mostly reading, and code is writing to shared files. In April 2026 Cognition updated its view: several agents can work if one does all the writing and the others review or advise. So I'd ask whether the sub-tasks write to the same thing, and whether the result is worth the extra tokens. I'd also compare against one agent with the same token budget."

## Short entries

### Manus: keep the prompt prefix stable

Source: [Context Engineering for AI Agents, Manus](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus), 18 Jul 2025. Use it for [topic 5 Q6](05-design-patterns.md#caching) and [Q27](05-design-patterns.md#cost-analysis-and-drift), which works out the cost for a 50-step agent.

| | |
| --- | --- |
| What they do | Keep the start of the prompt identical, only append to the context, and serialise JSON in a fixed order, so the provider's cache is reused. Block a tool while the model is choosing instead of removing its definition, because a changed tool list invalidates the cache |
| Figures given | Input to output tokens average about 100 to 1. A typical task takes about 50 tool calls. Cached input cost $0.30 per million tokens on Claude Sonnet against $3 uncached at the time |
| Kind of claim | The author's opinion from rebuilding the agent framework four times. No before-and-after cost, and the author says it isn't universal |
| Say in an interview | "An agent resends its whole history at every step, so I'd check the cache hit rate first. A timestamp at the top of the system prompt is enough to lose the cache." |

### Dropbox Dash: fewer tools

Source: [How Dash uses context engineering for smarter AI, Dropbox](https://dropbox.tech/machine-learning/how-dash-uses-context-engineering-for-smarter-ai), 17 Nov 2025. Use it for [topic 3 Q6](03-ai-agents-memory-and-mcp.md#design).

| | |
| --- | --- |
| What they do | Replaced the separate search tools of each connected app with one search tool over one index. Ranked results with a knowledge graph before the model saw them. Moved query writing to its own agent when its instructions took too much context |
| Figures given | None. The post says more tools made decisions slower and less accurate, without measurements |
| Kind of claim | Opinion based on internal experiments |
| Say in an interview | "Dropbox reported that merging its retrieval tools into one helped, though they gave no numbers. I'd measure tool-selection accuracy before and after merging." |

### Meta: the Agents Rule of Two

Source: [Agents Rule of Two, Meta](https://ai.meta.com/blog/practical-ai-agent-security/), 31 Oct 2025. Use it for [topic 7 Q3](07-ai-security.md#prompt-injection).

| | |
| --- | --- |
| The rule | Within one session, an agent should have at most two of these: it processes untrusted input; it can reach sensitive systems or private data; it can change state or communicate externally |
| If it needs all three | It shouldn't run on its own. It needs supervision, through human approval or another reliable means of validation. A session can also move between pairs if the move breaks the attack path, for example by disabling communication before opening internal systems |
| Kind of claim | A design rule, meant to last until prompt injection can be reliably detected. No measurements. Meta says it adds to least privilege and doesn't replace it, and that it doesn't cover other risks such as agent mistakes |
| Say in an interview | "An email assistant reads untrusted mail, sees private mail and can send. That's all three, so I'd let it draft freely and require approval to send to a new recipient." |

### Airbnb: a test migration with LLMs

Source: [Accelerating large-scale test migration with LLMs, Airbnb](https://airbnb.tech/infrastructure/accelerating-large-scale-test-migration-with-llms/), 1 Apr 2025. Use it for [topic 6 Q19](06-ai-system-design.md#batch-queues-and-long-running-work).

| | |
| --- | --- |
| What they do | Move each test file through fixed validation steps. When a step fails, send the errors and the current file back to the model and retry up to a limit. Then study a few failures of one type, fix the prompt or script, and rerun everything that failed |
| Figures given | Nearly 3,500 files. 75% passed in the first 4-hour bulk run and 97% after 4 more days of tuning. People finished the rest in about a week. Six weeks in total. Hard files took 50 to 100 retries |
| Kind of claim | Measured by Airbnb, except the comparison: 1.5 years was its estimate for doing the work by hand |
| What it doesn't say | The model used or the cost. It says overall test coverage was kept but gives no figures |
| Say in an interview | "This suits an LLM because each file has an automatic check. I'd build the validators first, then the retry loop, and plan for people to finish the last few percent." |

### OpenAI: a codebase written by agents

[Harness engineering, OpenAI](https://openai.com/index/harness-engineering/), 11 Feb 2026: a team that grew from three to seven engineers built an internal beta of about a million lines in five months without writing code by hand, using an instruction file of about 100 lines and linters to enforce the architecture; the "one tenth of the time" is OpenAI's estimate, and lines of code don't measure quality.

## How to use a case in an interview answer

Give your own design first and use the case to support one decision in it. One or two cases in an interview are enough.

1. **Answer the question.** "I'd narrow the tables before generating SQL."
2. **Name the source and date.** "Uber described this in a September 2024 post."
3. **Give the mechanism.** Say what they did and why it helped. This shows more understanding than the headline number.
4. **State the number with its limit.** Say "Uber estimated", "on their internal eval" or "no baseline given".
5. **Say what you would do differently**, and how you would measure it.

| Avoid | Say instead |
| --- | --- |
| "Uber cut query writing from 10 minutes to 3" | "Uber estimated about 10 minutes down to 3" |
| "DoorDash's guardrails remove 90% of hallucinations, so ours will too" | "DoorDash reports a 90% drop without a baseline, so I'd measure ours" |
| "Multi-agent is 90% better" | "On Anthropic's internal research eval, with far more tokens" |
| "Stripe's agents merge code without review" | "Stripe's agents run without approval prompts, and people review every pull request" |
| "Cognition says never build multi-agent systems" | "Cognition argued that in 2025 and narrowed it in 2026" |

**If the interviewer asks "have you built this?"**, be plain about it: "No, I've read their public post. The closest thing I've done is...", then give your own example. For the GitHub case, an analyst could say: "In forecasting projects I compared candidate models on an error metric, MAPE, and got business sign-off before finalising one. I'd use the same approach here: agree on the metric and the threshold first, then compare models." Use a line like this only if it is true for you.

**If you work or have worked with a company on this page**, use only what its public post says and make clear that you are describing the post.

**Practice.** Pick two cases. Tell each one aloud in 60 seconds without reading, then check three things: did you name the source and date, did you say what kind of claim the number is, and did you say what you would do differently?

---

[← Back to contents](README.md) · Design questions: [6. AI system design](06-ai-system-design.md) · Plan: [Study guide](STUDY_GUIDE.md)
