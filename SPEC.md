# Theme Extraction Spec

## Core: Theme Extraction and Representative Comments

Build a pipeline that reads the survey comments and produces a structured output containing:

- A set of **themes** that summarise what employees are talking about
- For each theme, a selection of **representative comments** that illustrate the theme
- A brief **label or description** for each theme

**Definitions to use:**

- **Theme:** a coherent topic or concern that appears across multiple comments. There is no prescribed number of themes — use your judgement.
- **Representative comment:** an actual comment from the dataset (not generated or paraphrased) that clearly illustrates the theme. Aim for two to five per theme.

Your pipeline should take the CSV as input and produce the themed output. How you structure and store the output is up to you — a JSON file, a set of structured files, a database, or anything else that captures the themes and their representative comments is fine.
