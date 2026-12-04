# Introduction

## LangGraph for a verification agent

### Dynamic loop

Verification agent chooses which tool to call and what arguments to pass:

- ```get_lab_trend("eGFR", start_date="2025-01-01")```
- ```get_medication_history(drug="metformin")``` 
- ```search_notes("why was metformin reduced")```

Agent also chooses sequence to use these calls; for example, it dynamically decides to review lab data first and then medication history before terminating the review process:

e.g. 
```
agent → tools (labs) → agent → tools (meds) → agent → verify
```

Or, when budget exhausted, agent terminates:

```
agent → tools → agent → [budget exhausted, no tools] → verify
```


### Revision loop:

When ```verify``` returns ```needs_revision```, agent is called again 





<details>

<summary> LangGraph explained</summary>

**Toy example: a customer support agent**


<table>
<tr>

<td width="20%" valign="top">
<img width="334" height="624" alt="image" src="https://github.com/user-attachments/assets/0553918f-77ea-4d29-ba5d-d134cdd9df74" />
</td>

<td width="80%" valign="top">

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

# 1. Define shared state
class SupportState(TypedDict):
    question: str
    category: str
    answer: str

# 2. Define nodes
def classify(state):
    question = state["question"]

    if "payment" in question.lower():
        return {"category": "billing"}

    return {"category": "technical"}

def billing_agent(state):
    return {"answer": "Billing support response"}

def technical_agent(state):
    return {"answer": "Technical support response"}

# 3. Define routing logic
def route(state):
    return state["category"]

# 4. Create graph
builder = StateGraph(SupportState)
builder.add_node("classify", classify)
builder.add_node("billing", billing_agent)
builder.add_node("technical", technical_agent)

# 5. Connect nodes
builder.add_edge(START, "classify")
builder.add_conditional_edges(
    "classify",
    route,
    {
        "billing": "billing",
        "technical": "technical"
    }
)

builder.add_edge("billing", END)
builder.add_edge("technical", END)

# 6. Compile and execute
graph = builder.compile()

result = graph.invoke({
    "question": "I have a payment problem"
})

print(result["answer"])
```

</td>
</tr>
</table>


```mermaid
flowchart TD
    A([START: Customer Question]) --> B[Classify Question]
    B --> C{Conditional Routing}
    C -->|Billing| D[Billing Agent]
    C -->|Technical| E[Technical Agent]
    D --> F[Billing Response]
    E --> G[Technical Response]
    F --> H([END])
    G --> H
```

</details>


## LangSmith


```observability.py``` implements logging of the verification agent  