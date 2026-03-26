# AI Engineering Take-Home Exercise

## Background

Culture Amp is an employee experience platform. Our customers run employee engagement surveys that generate thousands of free-text comments. Today, People & Culture teams read these comments manually to identify themes and select representative quotes for leadership reports. Your job is to automate this.

You are provided with a CSV file containing survey responses from a single customer's most recent engagement survey:

- `survey_comments.csv` — one row per response, with a response ID, date, department, survey question, and the free-text comment

A sample data file is provided separately.

---

## The Task

### Core: Theme Extraction and Representative Comments

Build a pipeline that reads the survey comments and produces a structured output containing:

- A set of **themes** that summarise what employees are talking about
- For each theme, a selection of **representative comments** that illustrate the theme
- A brief **label or description** for each theme

**Definitions to use:**

- **Theme:** a coherent topic or concern that appears across multiple comments. There is no prescribed number of themes — use your judgement.
- **Representative comment:** an actual comment from the dataset (not generated or paraphrased) that clearly illustrates the theme. Aim for two to five per theme.

Your pipeline should take the CSV as input and produce the themed output. How you structure and store the output is up to you — a JSON file, a set of structured files, a database, or anything else that captures the themes and their representative comments is fine.

### Going Further

We've kept the core task deliberately limited in scope. Beyond it, there are several directions you could take this depending on your background and the type of work you find most interesting. These are all valid approaches — we're not looking for you to cover all of them, and we don't favour one over the others. Choose the direction that best reflects how you think and work.

**Pipeline design:** How would you structure this as a production pipeline? Consider how you would separate concerns between preprocessing, analysis and grouping, and output formatting — whether that's embedding and clustering, LLM-driven extraction, an agentic workflow, or a combination. Think about configuration management, reproducibility, and how another engineer would run and modify this.

**LLM integration:** If you use an LLM as part of your approach, how do you handle it as an engineering concern? Consider structured output parsing, error handling, cost management, prompt versioning, and what happens when the model you depend on changes or is deprecated.

**Evaluation and quality:** How do you know the output is good? Consider how you would assess theme quality, detect regressions if the pipeline changes, or validate results against human judgement. What does "good enough" look like for this problem?

**Data quality and preprocessing:** The data has characteristics you would encounter in real survey responses. Consider how your pipeline handles edge cases and what preprocessing steps are necessary to produce good results.

**Scale and production concerns:** How would this pipeline work across many customers, each with their own survey data? Consider multi-tenancy, incremental processing, cost management, and how the pipeline would be deployed and monitored.

**Semantic search and tool integration:** If your pipeline computes embeddings, consider what else they enable beyond clustering. How would you persist them for reuse? Could you expose the survey data through a semantic search interface — for example, letting a People & Culture analyst ask natural-language questions and retrieve relevant comments? Think about storage choices, retrieval design, and how an AI assistant or agent might use this as a tool.

---

## What We're Looking For

We are not looking for a perfect or complete solution. We are looking for a working pipeline and design decisions that we can talk through together in the follow-up interview.

Use whichever language, libraries, or models you are most comfortable with — the important thing is that you can explain your approach and its trade-offs in the interview. We care more about engineering quality and reasoning than algorithmic novelty. **We encourage the use of coding agents and AI-assisted development tools.** Using them well is part of working effectively as an engineer. We'll ask about your tooling and working process in the interview, so be ready to talk about how you used these tools — not just what they produced.

**The deliverable is a codebase, not a notebook.** We want to see code that is structured, readable, and could be extended by another engineer. A notebook for initial exploration is fine, but the pipeline itself should be runnable as a script or set of scripts.

Be prepared to:

- Walk us through your approach and the decisions you made
- Discuss data quality issues you noticed and how you handled them
- Talk about what you would do differently with more time or at greater scale

**Suggested time investment: two to three hours.** Please don't spend significantly more than this — the goal is a foundation for a conversation, not a production-ready system.

---

## Submission

There is no need to submit anything in advance. Bring your solution to the interview — we will ask you to walk us through it and discuss your decisions. Make sure you have it open and ready to share your screen.
