"""Web service that predicts whether a browsing session ends in a purchase.

Usage:
    uv run uvicorn predict:app --host 0.0.0.0 --port 9696

The interactive documentation is at http://localhost:9696/docs
"""

import pickle
import threading
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

MODEL_PATH = Path("model.bin")
THRESHOLD = 0.20  # chosen in the notebook, section 7.4

if not MODEL_PATH.exists():
    raise RuntimeError(f"{MODEL_PATH} not found. Train the model first: uv run python train.py")

with MODEL_PATH.open("rb") as file:
    model = pickle.load(file)

# scikit-learn changes a global list of Python while it predicts. Simultaneous predictions
# can break that list and fill the log with warnings, so they are made one at a time
model_lock = threading.Lock()

# The upper limits only stop absurd numbers: a session lasts one day at most
Pages = Annotated[int, Field(ge=0, le=10_000)]
Seconds = Annotated[float, Field(ge=0, le=86_400)]
# A new browser or traffic source can appear at any time, so any code is accepted.
# The model ignores the codes that it has never seen
Code = Annotated[int, Field(ge=1)]


class Session(BaseModel):
    """What the store knows about a session while the visitor is still browsing.

    The model ignores categories it has never seen, so a typo in a field name, a month or
    a visitor type would change the answer without any warning. They are refused instead.
    """

    administrative: Pages
    administrative_duration: Seconds
    informational: Pages
    informational_duration: Seconds
    productrelated: Pages
    productrelated_duration: Seconds
    specialday: Annotated[float, Field(ge=0, le=1)]
    # The dataset writes June in full and has no sessions from January and April
    month: Literal["Jan", "Feb", "Mar", "Apr", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    visitortype: Literal["Returning_Visitor", "New_Visitor", "Other"]
    weekend: bool
    operatingsystems: Code
    browser: Code
    region: Code
    traffictype: Code

    model_config = {
        "extra": "forbid",
        "json_schema_extra": {
            "examples": [
                {
                    "administrative": 3,
                    "administrative_duration": 40,
                    "informational": 0,
                    "informational_duration": 0,
                    "productrelated": 24,
                    "productrelated_duration": 3830,
                    "specialday": 0,
                    "month": "Nov",
                    "visitortype": "New_Visitor",
                    "weekend": False,
                    "operatingsystems": 1,
                    "browser": 1,
                    "region": 7,
                    "traffictype": 8,
                }
            ]
        },
    }


class Prediction(BaseModel):
    purchase_probability: float
    purchase: bool


# A session takes about 400 bytes. A huge request is refused before it fills the memory
app = FastAPI(title="Online shoppers purchase prediction", max_body_size=10_000)


@app.exception_handler(RequestValidationError)
async def refuse(request: Request, error: RequestValidationError) -> JSONResponse:
    # The default answer without the refused value. NaN and Infinity, for example, can't
    # be written in JSON, and repeating them would turn the 422 into a 500 error
    detail = [{key: item[key] for key in item if key != "input"} for item in error.errors()]
    return JSONResponse({"detail": detail}, status_code=422)


@app.get("/health")
async def health() -> dict[str, str]:
    # async: answers without waiting in line behind the predictions
    return {"status": "ok"}


@app.post("/predict")
def predict(session: Session) -> Prediction:
    features = session.model_dump()
    for name in ("operatingsystems", "browser", "region", "traffictype"):
        features[name] = str(features[name])  # categories in the model, not quantities

    with model_lock:
        probability = float(model.predict_proba([features])[0, 1])
    return Prediction(purchase_probability=probability, purchase=probability >= THRESHOLD)
