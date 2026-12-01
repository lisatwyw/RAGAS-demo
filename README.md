
RAGAS-demos

|  | |
| :-- | :-- |
| LangChain | Provides tools to implement vector databases, doc loaders |
| LangGraph | Orchestrate AI workflows and agents <br /> Graphs are used to implement as execution can follow different paths depending on the situation. |
| LangSmith | "Craftsmanship'': Test and debug  | 
| RAGAS | Evaluate how well RAG works |

Live demo deployed on [Posit Cloud](https://lisatwyw-ragas-demo.share.connect.posit.cloud)


<br/>
<br/>
<img width="1356" height="470" alt="image" src="https://github.com/user-attachments/assets/b37b93aa-d32d-4677-a2d1-6eb33e51fea6" />

<br/>
<br/>


<details>
    
</details>


<details>

<summary>LangGraph</summary>

Example of a *customer support agent*

<table>
<tr>

<td width="20%" valign="top">  
<img width="334" height="624" alt="image" src="https://github.com/user-attachments/assets/0553918f-77ea-4d29-ba5d-d134cdd9df74" />




</td>

<td width="80%" valign="top">  

```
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


<details>
    
```
flowchart TD
    A([START: Customer Question]) --> B[Classify Question]

    B -> C{Conditional Routing}

    C ->|Billing| D[Billing Agent]
    C ->|Technical| E[Technical Agent]

    D -> F[Billing Response]
    E -> G[Technical Response]

    F -> H([END])
    G -> H
```

</details>
  
</details>
