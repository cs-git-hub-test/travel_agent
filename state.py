
from typing import TypedDict, Optional, Any


class TravelState(TypedDict, total=False):

    # User requirements
    destination: str
    days: int
    budget: float
    travelers: int
    travel_style: str
    travel_dates: str

    # Agent research
    destination_research: str

    # Generated plan
    itinerary: dict
    cost_breakdown: dict
    estimated_total: float

    # Budget validation
    budget_status: str
    revision_count: int

    # Human approval
    approval_decision: Optional[bool]

    # Final result
    status: str
    final_response: str
