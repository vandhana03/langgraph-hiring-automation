import os
from dotenv import load_dotenv

load_dotenv()

#LLM
from langchain_openai.chat_models import ChatOpenAI
llm=ChatOpenAI(model="gpt-4o-mini")

#state
from typing_extensions import TypedDict

class State(TypedDict):
    application:str
    experience_level:str
    skill_match:str
    response:str

#Graph
from langgraph.graph import StateGraph, START, END
workflow=StateGraph(State)

from langchain_core.prompts import ChatPromptTemplate

#nodes
def categorize_experience(state:State)->State:
    print("\n categorizing the experience level of candidate")
    prompt=ChatPromptTemplate.from_template(
        "categorize candidate into only one:\n"
        "Entry-level OR mid-level OR senior-level.\n"
        "Do not add anything else"
        "Application:{application}"
    )
    chain=prompt | llm
    experience_level=chain.invoke({"application":state["application"]}).content.strip()
    print(f"Experience level:{experience_level}")
    return {"experience_level":experience_level}

def assess_skillset(state:State)->State:
    print("\n Assessing the skillset of candidate")
    prompt=ChatPromptTemplate.from_template(
        "you are evaluating a python/django backend role.\n"
        "respond only with one word: Match or No Match"
        "do not add anything else.\n"
        "Application: {application}"
    )
    chain=prompt | llm
    skill_match=chain.invoke({"application":state["application"]}).content.strip()
    print(f"skill match:{skill_match}")
    return {"skill_match":skill_match}

def schedule_interview(state:State)->State:
    print("\n scheduling interview")
    return {"response":"candidates has been shorlisted for interview"}

def escalate_to_recruiter(state:State)->State:
    print("\n escalating to recruiter")
    return {"response":"candidates has senior-level experience but doesn't match job skills"}

def reject_application(state:State)->State:
    print("\n sending rejection mail")
    return {"response":"candidates doesn't meet JD and has been rejected"}

#Routing

def route_app(state:State):
    if state["skill_match"]=="Match":
        return "schedule_interview"
    elif state["experience_level"].strip().lower()=="senior-level":
        return "escalete_to_recruiter"
    else:
        return "reject_application"
    
#build graph

workflow.add_node("categorize_experience", categorize_experience)
workflow.add_node("assess_skillset", assess_skillset)
workflow.add_node("schedule_interview", schedule_interview)
workflow.add_node("escalate_to_recruiter", escalate_to_recruiter)
workflow.add_node("reject_application", reject_application)

workflow.add_edge(START, "categorize_experience")
workflow.add_edge("categorize_experience", "assess_skillset")

workflow.add_conditional_edges("assess_skillset", route_app)

workflow.add_edge("schedule_interview", END)
workflow.add_edge("escalate_to_recruiter", END)
workflow.add_edge("reject_application", END)

# Compile
app = workflow.compile()


#run
result = app.invoke({
    "application": "Machine Learning engineer with Python, TensorFlow, 3 years experience"
})

print("\nFinal Output:")
print(result)

#Graph (Mermaid text)

print("\nMermaid Graph:\n")
print(app.get_graph().draw_mermaid())

