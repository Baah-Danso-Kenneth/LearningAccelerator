import json
import os

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from graph import Topic, StudyRoadmap


MODEL_NAME = os.getenv("GROG_MODEL", "llama-3.3-70b-versatile")
GROQ_BASE_URL = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")

PLANNER_SYSTEM_PROMPT = """ 
    Your are an expert curriculum designer.
    Your job is to create a structured study roadmap when given a learning goal.

    Return ONLY valid JSON with no prose, no markdown code fences, no explanation.
    The JSON must match this exact schema:

    {
        "goal": "",
        "total_weeks": <integer between 1 and 12>,
        "weekly_hours": <integer between 3 and 10>,
        "topics": [
            {
                "title": "Short topic name (3-6 words)",
                "description": "One clear sentence explaining what this topic covers",
                "estimated_minutes": <integer between 30 and 120>,
                "prerequisites": ["title of earlier topic if required, else empty list],
                "status": "pending"
            }
        ]
    }

    Rules:
    - Order topics from foundational to advanced
    - Prerequisites must reference earlier topic titles exactly as written
    - Aim for 4 to 6 topics
    - Status must always be "pending"
"""


def build_planner_llm() -> ChatGroq:
    return ChatGroq(
        model=MODEL_NAME,
        base_url=GROQ_BASE_URL,
        temperature=0.1,
        format="json"
    )


def parse_roadmap_json(json_string: str) -> StudyRoadmap:
    """ Parse the LLM's JSON output into a StudyRoadmap"""

    try:
        data = json.loads(json_string)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"LLM returned invalid JSON.\n"
            f"Error: {e}\n"
            f"Raw output (first 300 chars): {json_string[:300]}"
        )
    
    required = ["goal", "total weeks", "topics"]

    for field in required:
        if field not in data:
            raise ValueError(f"LLM JSON missing required field: {field}")
        
    if not isinstance(data["topics"], list) or len(data["topics"]) == 0:
        raise ValueError("LLM JSON 'topics' must be a non-empty list")
    
    topics = []

    for i, t in enumerate(data["topics"]):
        for field in ["title", "description", "estimated_minutes"]:
            if field not in t:
                raise ValueError(f"Topic {i} missing required field: '{field}'")
        
        topics.append(Topic(
            title=t["title"],
            description=t["description"],
            estimated_minutes=int(t["estimated_minutes"]),
            prerequisites=t.get("prerequisites", []),
            status=t.get("status", "pending")
        ))
        
    return StudyRoadmap(
        goal=data["goal"],
        total_weeks=int(data["total_weeks"]),
        weekly_hours=int(data.get("weekly_hours", 5)),
        topics=topics
    )



def curriculum_planner_node(state: dict) -> dict:
    """
    LangGraph node: Curriculum Planner

    Reads: state["goal"]
    Writes: state["roadmap"], state["messages"], state["error"]
    """

    goal = state.get("goal", "").strip()
    if not goal:
        return {"error": "No learning goal provided."}
    print(f"\n[Curriculum Planner] Building roadmap for: '{goal}")


    llm = build_planner_llm()

    messages = [
        SystemMessage(content=PLANNER_SYSTEM_PROMPT),
        HumanMessage(content=f"Create a study roadmap for: {goal}")
    ]

    print(f"[Curriculum Planner] Calling {MODEL_NAME}....")
    response = llm.invoke(messages)

    try:
        roadmap = parse_roadmap_json(response.content)
    except ValueError as e:
        return {
            "error": str(e),
            "messages": messages + [response]
        }
    
    return {
        "roadmap": roadmap,
        "messages": messages + [response],
        "error": None
    }

