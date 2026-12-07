
from pydantic import BaseModel, Field
from typing import List


class DayPlan(BaseModel):
    day: int
    title: str
    activities: List[str]
    estimated_daily_cost: float


class CostBreakdown(BaseModel):
    transport: float
    accommodation: float
    food: float
    activities: float
    miscellaneous: float
    total: float


class TravelPlan(BaseModel):
    destination: str
    summary: str
    days: List[DayPlan]
    cost_breakdown: CostBreakdown
    travel_tips: List[str]
