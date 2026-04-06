import io
import logging
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
from starlette.responses import JSONResponse
import pandas as pd
from model import detect_anomalies

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger('python-service')

app = FastAPI(title='Anomaly Detection ML Service')
app.add_middleware(CORSMiddleware, allow_origins=['*'], allow_methods=['*'], allow_headers=['*'])

class TimeseriesPayload(BaseModel):
    timeseries: List[dict]
    thresholdFactor: Optional[float] = 3.0
    trainSplit: Optional[float] = 0.75
    targetColumn: Optional[str] = ''
    mode: Optional[str] = 'auto'

@app.get('/health')
async def health():
    return {'status': 'ok', 'service': 'python-service'}

@app.post('/detect')
async def detect(
    dataFile: Optional[UploadFile] = File(None),
    timeseries: Optional[str] = Form(None),
    thresholdFactor: float = Form(3.0),
    trainSplit: float = Form(0.75),
    targetColumn: str = Form(''),
    mode: str = Form('auto'),
    modelType: str = Form('dense'),  # 'dense' or 'lstm'
    windowSize: int = Form(50),
    stride: int = Form(5),
    latentDim: int = Form(8),
    epochs: int = Form(60)
):
    payload = None
    if dataFile is None and timeseries is None:
        raise HTTPException(status_code=400, detail='CSV file or timeseries JSON payload is required.')

    if dataFile:
        content = await dataFile.read()
        payload = pd.read_csv(io.BytesIO(content))
    else:
        try:
            payload = pd.DataFrame(pd.read_json(timeseries))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail='Could not parse timeseries JSON payload.') from exc

    try:
        result = detect_anomalies(
            data=payload,
            threshold_factor=thresholdFactor,
            train_split=trainSplit,
            target_column=targetColumn,
            mode=mode,
            model_type=modelType,
            window_size=windowSize,
            stride=stride,
            latent_dim=latentDim,
            epochs=epochs
        )
    except Exception as exc:
        logger.exception('anomaly_detection_failed')
        raise HTTPException(status_code=500, detail='Anomaly detection failed.') from exc

    return JSONResponse(content=result)
