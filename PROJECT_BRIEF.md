# WhyDown: Rule-Based Network Fault Diagnosis Expert System

## 1. Overview
WhyDown is an explainable expert system that diagnoses network connectivity
problems (e.g. "my internet is down"). It uses backward chaining: it starts
from candidate faults, tries to prove each one, and asks the user questions
only when it needs a missing fact. Every conclusion and every question must
be explainable.

This is a final-year computer science project. Code must be clean, readable,
and understandable line by line. The inference logic must be written
simply, with no heavy frameworks or black-box expert-system libraries.

## 2. Goals
- Diagnose common network faults through an interactive question flow
- Ask as few questions as possible
- Explain WHY a question is asked and HOW a conclusion was reached
- Handle uncertainty ("not sure" answers) with certainty factors
- Be evaluated against a simple ML baseline (decision tree)

## 3. Scope (v1)
Symptom branches:
1. No internet connection
2. Slow connection
3. Can't open specific websites (DNS issues)
4. Wi-Fi keeps disconnecting

Fault examples: router power/hardware failure, ISP outage, DHCP failure,
DNS failure, weak Wi-Fi signal, wrong IP configuration, faulty cable,
driver/adapter problem, firewall/proxy block, bandwidth saturation.

Out of scope for v1: PC hardware faults, automatic network scanning.

## 4. Tech stack
- Python 3.11+
- Rules stored in JSON files (editable without changing code)
- UI: Streamlit (chat-style) or Flask, pick the simpler option
- pytest for tests
- scikit-learn only for the decision tree baseline in evaluation

## 5. Folder structure
```
whydown/
├── PROJECT_BRIEF.md
├── rules/                 # JSON rule files, one per symptom branch
├── engine/
│   ├── memory.py          # working memory: known facts + certainty
│   ├── inference.py       # backward chaining with goal stack
│   ├── questions.py       # question selection and asking
│   ├── explain.py         # why / how explanations, rule traces
│   └── validator.py       # detects conflicting/redundant/unreachable rules
├── ui/                    # app interface
├── evaluation/
│   ├── scenarios.json     # test cases with known faults
│   ├── run_eval.py        # accuracy + avg questions asked
│   └── baseline_tree.py   # decision tree comparison
├── tests/
└── README.md
```

## 6. Rule format (example)
```json
{
  "id": "R12",
  "if": [
    {"fact": "ping_ip_works", "value": true},
    {"fact": "ping_domain_works", "value": false}
  ],
  "then": {"fact": "fault", "value": "dns_failure", "cf": 0.9},
  "source": "Microsoft network troubleshooting guide",
  "fix": ["Change DNS to 8.8.8.8", "Run ipconfig /flushdns"]
}
```
Each rule has: id, conditions, conclusion with certainty factor,
a source reference, and fix steps.

## 7. Core behaviour
- Backward chaining with an explicit goal stack
- If a needed fact is unknown and no rule can derive it, ask the user
- Answers: yes / no / not sure (not sure lowers certainty)
- Never ask the same question twice
- Pick the next question that helps resolve the most candidate faults
- Combine certainty factors when multiple rules support the same fault
- Final output: ranked list of likely faults, each with certainty,
  explanation trace, and fix steps

## 8. Explanation features
- "Why?": shown at any question, explains which hypothesis the question
  is trying to prove and which rule needs it
- "How?": shown for any conclusion, displays the chain of rules and facts
- Full reasoning trace viewable at the end

## 9. Evaluation plan
- 30-50 scenarios with known correct faults
- Metrics: diagnosis accuracy, average questions per diagnosis
- Compare with a decision tree trained on the same scenarios
  (accuracy, question count, explainability)
- Optional: small user test with 5-10 people

## 10. Rules for the AI agent
- Keep code simple and commented where logic is non-obvious
- No unnecessary abstractions or over-engineering
- Do not use expert-system libraries (Experta, PyKE, etc.)
- Write tests alongside each engine module
- Make the UI clean and plain, not flashy or template-looking
- Ask before adding dependencies