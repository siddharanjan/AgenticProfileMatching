# Agentic Profile Matching

A resume screening assistant built with LangGraph. It screens 100 resumes, picks the top 10, looks at them in detail and gives a hire / no-hire recommendation. You can then ask questions or change the requirements in chat.

## Setup

Needs Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python matching_agent.py              # CLI with 100 sample resumes
python matching_agent.py ./resumes    # CLI with your own PDF, DOCX or TXT files
python -m streamlit run app.py        # web interface
python -m pytest -q                   # tests
```

No API key is needed by default. To use OpenAI, copy `.env.example` to `.env`, add your key and run `python matching_agent.py --llm --hybrid --deep-llm`. `--llm` parses your messages, `--hybrid` adds vector search and `--deep-llm` reads the finalist resumes. This costs money and works on the sample resumes.

## Graph

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	understand_intent(understand_intent)
	prepare_approval(prepare_approval)
	confirm_approval(confirm_approval)
	extract_requirements(extract_requirements)
	search_resumes(search_resumes)
	initial_screening(initial_screening)
	deep_analysis(deep_analysis)
	rank_candidates(rank_candidates)
	generate_recommendation(generate_recommendation)
	plan_tool(plan_tool)
	confirm_file(confirm_file)
	tools(tools<hr/><small><em>__tools = compare_candidates, generate_interview_questions, list_files, read_file, search_in_file, write_file, delete_file</em></small>)
	generate_report(generate_report)
	human_feedback(human_feedback)
	__end__([<p>__end__</p>]):::last
	__start__ --> understand_intent;
	confirm_approval -. &nbsp;approved&nbsp; .-> __end__;
	confirm_approval -. &nbsp;notice&nbsp; .-> generate_report;
	confirm_approval -. &nbsp;continue&nbsp; .-> understand_intent;
	confirm_file -. &nbsp;notice&nbsp; .-> generate_report;
	confirm_file -. &nbsp;tool_result&nbsp; .-> tools;
	deep_analysis --> rank_candidates;
	extract_requirements -. &nbsp;clarify&nbsp; .-> generate_report;
	extract_requirements -. &nbsp;ready&nbsp; .-> search_resumes;
	generate_recommendation --> generate_report;
	generate_report --> human_feedback;
	human_feedback --> understand_intent;
	initial_screening --> deep_analysis;
	plan_tool -. &nbsp;confirm&nbsp; .-> confirm_file;
	plan_tool -. &nbsp;reply&nbsp; .-> generate_report;
	plan_tool -. &nbsp;tool_result&nbsp; .-> tools;
	prepare_approval -. &nbsp;approve&nbsp; .-> confirm_approval;
	prepare_approval -. &nbsp;notice&nbsp; .-> generate_report;
	rank_candidates --> generate_recommendation;
	search_resumes --> initial_screening;
	tools --> generate_report;
	understand_intent -. &nbsp;end&nbsp; .-> __end__;
	understand_intent -. &nbsp;search_or_edit&nbsp; .-> extract_requirements;
	understand_intent -. &nbsp;notice&nbsp; .-> generate_report;
	understand_intent -. &nbsp;follow_up_or_file&nbsp; .-> plan_tool;
	understand_intent -. &nbsp;approve&nbsp; .-> prepare_approval;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

## Folders

```
matching_agent.py   LangGraph state machine (main file)
cli.py              command line chat
app.py              Streamlit chat
core/               state, models, scoring, reports, OpenAI calls
tools/              agent tools and file tools
rag/                resume chunking and search
web/                Streamlit session and table data
tests/              tests
```

## Scoring

Required skills 40, experience 30, project work 20, preferred skills 10. Unused parts are left out and the rest scaled to 100. Candidates who meet every requirement are listed first, then by score. Equal scores are ordered by years of experience.

A candidate is a **Hire** only when every required item is backed by the resume.

## Test scenarios

| # | Conversation | What happens |
|---|---|---|
| 1 | "Find me candidates with React and 3+ years experience" | 100 resumes screened, top 10 shown |
| 2 | then "Compare the top 3 matches side by side" | Comparison table |
| 3 | then "Why did John rank higher than Jane?" | Same score, John has more experience |
| 4 | then "Make AWS mandatory", "show changes" | Re-ranked, changes explained |
| 5 | then "Replace React with Python" | React removed, Python required |
| 6 | then "Tell me about John", "Who should we hire?" | Candidate summary and decisions |
| 7 | then "Generate interview questions for Jane" | Screening questions |
| 8 | "React and 5 years", "approve", "yes" | Shortlist approved and session ends |

Other commands: `/help`, `/candidate Jane`, `/export shortlist.md`, `/reset`, `done`.

## Limitations

- Without `--llm`, requests are matched with simple rules, so unusual wording may be missed.
- Only the skills listed in `core/screening.py` are recognised.
- Experience must be written as years ("3 years of React"). Date ranges are not added up.
- Sessions are kept in memory and are lost when the program closes.
- The recommendation is a guide. A person should make the hiring decision.
