"""Reject incomplete snapshots rather than silently assigning a zero-usage profile."""
from pydantic import BaseModel,ConfigDict,Field

class UsageSnapshot(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True,allow_inf_nan=False)
    failed_calls:int=Field(ge=0,le=1_000_000)
    complaint:int=Field(ge=0,le=1)
    tenure_months:int=Field(ge=0,le=1200)
    charge_band:int=Field(ge=0,le=10)
    talk_seconds:int=Field(ge=0,le=1_000_000_000)
    call_count:int=Field(ge=0,le=10_000_000)
    sms_count:int=Field(ge=0,le=10_000_000)
    distinct_numbers:int=Field(ge=0,le=1_000_000)
    tariff:int=Field(ge=0,le=99)

class RiskRequest(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True)
    case_id:str=Field(min_length=1,max_length=60)
    snapshot:UsageSnapshot

class RiskResponse(BaseModel):
    case_id:str
    release:str
    churn_probability:float
    threshold:float
    disposition:str
    warnings:list[str]
