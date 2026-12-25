# WhyDown

Rule-based network fault diagnosis expert system using backward chaining, certainty factors, and full `Why?` / `How?` explanations.

See [PROJECT_BRIEF.md](PROJECT_BRIEF.md) for project scope, architecture, and design goals.

## Project Structure

```text
whydown/
├── PROJECT_BRIEF.md
├── rules/                 # JSON rule files, one per symptom branch
├── engine/
│   ├── memory.py          # working memory: known facts + certainty
│   ├── rules_loader.py    # JSON rule loading and schema parsing
│   ├── inference.py       # backward chaining with goal stack
│   ├── questions.py       # question selection and asking
│   ├── explain.py         # why / how explanations, rule traces
│   └── validator.py       # detects conflicting/redundant/unreachable rules
├── ui/                    # Streamlit app interface (app.py, helpers.py)
├── evaluation/
│   ├── scenarios.json     # test cases with known faults
│   ├── run_eval.py        # accuracy + avg questions asked
│   └── baseline_tree.py   # decision tree comparison
├── tests/                 # unit and integration tests (pytest)
├── requirements.txt
└── README.md
```

## Setup & Run

```bash
pip install -r requirements.txt
pytest
python -m streamlit run ui/app.py
```
