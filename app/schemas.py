
from datetime import datetime
from typing import Literal, Any

from pydantic import (
    BaseModel,
    Field,
    ConfigDict
)


# ============================================================
# SUPPORTED CATEGORICAL VALUES
# ============================================================

City = Literal[
    "Mumbai",
    "Bengaluru",
    "Pune",
    "Delhi",
    "Hyderabad"
]

Weather = Literal[
    "clear",
    "rain",
    "heavy_rain"
]

PaymentMode = Literal[
    "upi",
    "cod",
    "card",
    "wallet"
]


# ============================================================
# ORDER PREDICTION REQUEST
# ============================================================

class OrderRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        json_schema_extra={
            "example": {
                "restaurant_id": 61,
                "order_ts": "2026-01-22 18:56:00",
                "city": "Hyderabad",
                "items": 3,
                "order_value_inr": 566.0,
                "distance_km": 3.63,
                "prep_time_min": 15.9,
                "rider_load": 1.0,
                "weather": "rain",
                "payment_mode": "card",
                "promo_used": 0
            }
        }
    )

    restaurant_id: int = Field(
        gt=0,
        description="Restaurant identifier"
    )

    order_ts: datetime = Field(
        description="Order creation timestamp"
    )

    city: City

    items: int = Field(
        ge=1,
        description="Number of ordered items"
    )

    order_value_inr: float = Field(
        gt=0,
        description="Total order value in INR"
    )

    distance_km: float = Field(
        ge=0,
        description="Delivery distance in kilometres"
    )

    prep_time_min: float = Field(
        gt=0,
        description="Estimated preparation time"
    )

    rider_load: float = Field(
        ge=0,
        description="Current rider workload"
    )

    weather: Weather

    payment_mode: PaymentMode

    promo_used: Literal[0, 1]


# ============================================================
# ETA RESPONSE
# ============================================================

class ETAResponse(BaseModel):

    eta_minutes: float

    model_version: str


# ============================================================
# CANCELLATION RESPONSE
# ============================================================

class CancelRiskResponse(BaseModel):

    cancel_probability: float = Field(
        ge=0,
        le=1
    )

    flag: bool

    threshold: float = Field(
        ge=0,
        le=1
    )

    model_version: str


# ============================================================
# SUPPORT ASSISTANT REQUEST
# ============================================================

class SupportRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid"
    )

    question: str = Field(
        min_length=1,
        max_length=2000,
        description="Customer support question"
    )


# ============================================================
# SUPPORT ASSISTANT RESPONSE
# ============================================================

class SupportResponse(BaseModel):

    answer: str

    refused: bool

    sources: list[str]

    action: str

    generated: bool

    guardrails: dict[str, Any]
