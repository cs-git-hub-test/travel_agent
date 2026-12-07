
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt

from langchain_openai import ChatOpenAI

from backend.state import TravelState
from backend.schemas import TravelPlan
from dotenv import load_dotenv

load_dotenv()

llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0.3
)


# --------------------------------
# NODE 1: RESEARCH DESTINATION
# --------------------------------

def research_destination(state: TravelState):

    prompt = f"""
    You are a travel research assistant.

    Research the following destination:

    Destination: {state['destination']}

    Travel duration: {state['days']} days

    Travel style: {state['travel_style']}

    Provide:
    1. Important attractions
    2. Popular activities
    3. Local food recommendations
    4. Transportation options
    5. Important travel considerations

    Do not invent live prices, opening hours or availability.
    Clearly distinguish general knowledge from information
    that requires current verification.
    """

    response = llm.invoke(prompt)

    return {
        "destination_research": response.content
    }


# --------------------------------
# NODE 2: GENERATE ITINERARY
# --------------------------------

def generate_itinerary(state: TravelState):

    structured_llm = llm.with_structured_output(
        TravelPlan
    )

    previous_plan = state.get("itinerary", {})

    prompt = f"""
    You are an expert travel planner.

    Prepare a detailed travel itinerary.

    Destination: {state['destination']}
    Days: {state['days']}
    Budget: {state['budget']}
    Travelers: {state['travelers']}
    Travel style: {state['travel_style']}
    Travel dates: {state['travel_dates']}

    Destination research:
    {state['destination_research']}

    Previous plan:
    {previous_plan}

    Revision number:
    {state.get('revision_count', 0)}

    Instructions:

    1. Generate a day-wise itinerary.
    2. Include activities for each day.
    3. Estimate transportation expenses.
    4. Estimate accommodation expenses.
    5. Estimate food expenses.
    6. Estimate activity expenses.
    7. Include miscellaneous expenses.
    8. Try to remain within the customer's budget.
    9. Account for the number of travelers.
    10. Return costs in the same currency as the budget input.

    This is an estimated plan, not a live booking quotation.

    If a previous plan exists and exceeds the budget,
    revise it to reduce expenses.
    """

    plan = structured_llm.invoke(prompt)

    cost = plan.cost_breakdown

    # Recalculate total rather than trusting the LLM total
    total = (
        cost.transport
        + cost.accommodation
        + cost.food
        + cost.activities
        + cost.miscellaneous
    )

    plan_data = plan.model_dump()

    plan_data["cost_breakdown"]["total"] = total

    return {
        "itinerary": plan_data,
        "estimated_total": total
    }


# --------------------------------
# NODE 3: BUDGET VALIDATION
# --------------------------------

def budget_check(state: TravelState):

    total = state["estimated_total"]
    budget = state["budget"]

    if total <= budget:
        status = "Within budget"
    else:
        status = "Over budget"

    return {
        "budget_status": status
    }


# --------------------------------
# NODE 4: REVISE PLAN
# --------------------------------

def revise_plan(state: TravelState):

    return {
        "revision_count": (
            state.get("revision_count", 0) + 1
        )
    }


# --------------------------------
# CONDITIONAL ROUTING
# --------------------------------

def route_budget(state: TravelState):

    if state["budget_status"] == "Within budget":
        return "approval"

    if state.get("revision_count", 0) < 2:
        return "revise_plan"

    return "approval"


# --------------------------------
# NODE 5: HUMAN APPROVAL
# --------------------------------

def approval(state: TravelState):

    approval_result = interrupt({
        "message": "Please review your travel itinerary.",
        "destination": state["destination"],
        "estimated_total": state["estimated_total"],
        "budget": state["budget"],
        "budget_status": state["budget_status"],
        "itinerary": state["itinerary"]
    })

    return {
        "approval_decision": approval_result["approved"]
    }


# --------------------------------
# APPROVAL ROUTING
# --------------------------------

def route_approval(state: TravelState):

    if state["approval_decision"]:
        return "finalize"

    return "reject_plan"


# --------------------------------
# NODE 6: FINALIZE PLAN
# --------------------------------

def finalize(state: TravelState):

    return {
        "status": "Approved",
        "final_response": (
            f"Your trip to {state['destination']} "
            "has been approved."
        )
    }


# --------------------------------
# NODE 7: REJECT PLAN
# --------------------------------

def reject_plan(state: TravelState):

    return {
        "status": "Rejected",
        "final_response": (
            "The proposed travel itinerary was rejected. "
            "Please modify your preferences and generate "
            "another itinerary."
        )
    }


# --------------------------------
# BUILD GRAPH
# --------------------------------

def build_graph(checkpointer):

    builder = StateGraph(TravelState)

    builder.add_node(
        "research_destination",
        research_destination
    )

    builder.add_node(
        "generate_itinerary",
        generate_itinerary
    )

    builder.add_node(
        "budget_check",
        budget_check
    )

    builder.add_node(
        "revise_plan",
        revise_plan
    )

    builder.add_node(
        "approval",
        approval
    )

    builder.add_node(
        "finalize",
        finalize
    )

    builder.add_node(
        "reject_plan",
        reject_plan
    )

    builder.add_edge(
        START,
        "research_destination"
    )

    builder.add_edge(
        "research_destination",
        "generate_itinerary"
    )

    builder.add_edge(
        "generate_itinerary",
        "budget_check"
    )

    builder.add_conditional_edges(
        "budget_check",
        route_budget,
        {
            "approval": "approval",
            "revise_plan": "revise_plan"
        }
    )

    builder.add_edge(
        "revise_plan",
        "generate_itinerary"
    )

    builder.add_conditional_edges(
        "approval",
        route_approval,
        {
            "finalize": "finalize",
            "reject_plan": "reject_plan"
        }
    )

    builder.add_edge("finalize", END)
    builder.add_edge("reject_plan", END)

    return builder.compile(
        checkpointer=checkpointer
    )
