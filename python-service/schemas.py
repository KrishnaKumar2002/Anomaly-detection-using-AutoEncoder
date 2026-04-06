from typing import List, Optional
from pydantic import BaseModel

class TimeseriesEntry(BaseModel):
    timestamp: str
    values: dict

class DetectionRequest(BaseModel):
    timeseries: List[TimeseriesEntry]
    thresholdFactor: Optional[float] = 3.0
    trainSplit: Optional[float] = 0.75
    targetColumn: Optional[str] = ''
    mode: Optional[str] = 'auto'

class DetectionResponse(BaseModel):
    mode: str
    features: List[str]
    threshold: float
    trainSamples: int
    testSamples: int
    anomalyCount: int
    anomalies: List[dict]
    summary: dict
