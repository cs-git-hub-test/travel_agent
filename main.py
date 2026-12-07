
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from uuid import uuid4

from langgraph.types import Command

from backend.checkpointer import get_graph

from langfuse import get_client
from langfuse.langchain import CallbackHandler


app = FastAPI(
    title="AI Travel Agent API",
    description="Travel planning agent built with LangGraph"
)


langfuse = get_client()


class PlanRequest(BaseModel):

    destination: str = Field(min_length=2)
    days: int = Field(ge=1, le=30)
    budget: float = Field(gt=0)
    travelers: int = Field(ge=1, le=20)
    travel_style: str
    travel_dates: str = "Not specified"


class ApprovalRequest(BaseModel):

    thread_id: str
    approved: bool


@app.get("/health")
def health():

    return {"status": "healthy"}


# --------------------------------
# GENERATE TRAVEL PLAN
# --------------------------------

@app.post("/plan")
def create_plan(request: PlanRequest):

    thread_id = str(uuid4())

    initial_state = {
        "destination": request.destination,
        "days": request.days,
        "budget": request.budget,
        "travelers": request.travelers,
        "travel_style": request.travel_style,
        "travel_dates": request.travel_dates,

        "destination_research": "",
        "itinerary": {},
        "cost_breakdown": {},
        "estimated_total": 0.0,

        "budget_status": "",
        "revision_count": 0,

        "approval_decision": None,
        "status": "Planning",
        "final_response": ""
    }

    try:

        handler = CallbackHandler()

        with get_graph() as graph:

            result = graph.invoke(
                initial_state,
                config={
                    "configurable": {
                        "thread_id": thread_id
                    },
                    "callbacks": [handler]
                }
            )

        langfuse.flush()

        interruptions = result.get("__interrupt__", [])

        if not interruptions:
            raise HTTPException(
                status_code=500,
                detail="Travel approval interrupt was not created."
            )

        approval_data = interruptions[0].value

        return {
            "thread_id": thread_id,
            "status": "Awaiting approval",
            "approval_request": approval_data
        }

    except HTTPException:
        raise

    except Exception as e:

        langfuse.flush()

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# --------------------------------
# APPROVE OR REJECT TRAVEL PLAN
# --------------------------------

@app.post("/approve")
def approve_plan(request: ApprovalRequest):

    try:

        handler = CallbackHandler()

        with get_graph() as graph:

            result = graph.invoke(
                Command(
                    resume={
                        "approved": request.approved
                    }
                ),
                config={
                    "configurable": {
                        "thread_id": request.thread_id
                    },
                    "callbacks": [handler]
                }
            )

        langfuse.flush()

        return {
            "status": result["status"],
            "message": result["final_response"],
            "itinerary": result["itinerary"],
            "estimated_total": result["estimated_total"]
        }

    except Exception as e:

        langfuse.flush()

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
