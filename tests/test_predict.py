"""The web service: its answers, the requests it refuses and many requests at once."""

import json
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor

import pytest

# The example of the README, a session of the test set that ended in a purchase
SESSION = {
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
JSON = {"Content-Type": "application/json"}


def refused_field(response):
    """The field that the service blames, after checking that it refused the request."""
    assert response.status_code == 422
    return response.json()["detail"][0]["loc"][-1]


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_likely_purchase_gets_a_yes(client):
    answer = client.post("/predict", json=SESSION).json()

    assert answer["purchase_probability"] == pytest.approx(0.528, abs=0.02)
    assert answer["purchase"] is True


def test_one_page_visit_gets_a_no(client):
    visit = {"administrative": 0, "administrative_duration": 0, "productrelated": 1, "productrelated_duration": 0}
    answer = client.post("/predict", json=SESSION | visit).json()

    assert answer["purchase_probability"] < 0.20
    assert answer["purchase"] is False


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("month", "Jun"),  # the dataset writes June
        ("visitortype", "returning"),
        ("weekend", "maybe"),
        ("productrelated", -1),
        ("productrelated_duration", 1e300),
        ("specialday", 1.5),
        ("browser", "Chrome"),
        ("region", None),
        ("pagevalues", 12.5),  # left out of the model
    ],
)
def test_wrong_value_is_refused(client, field, value):
    response = client.post("/predict", json=SESSION | {field: value})

    assert refused_field(response) == field


@pytest.mark.parametrize("field", SESSION)
def test_every_field_is_required(client, field):
    incomplete = {name: value for name, value in SESSION.items() if name != field}

    assert refused_field(client.post("/predict", json=incomplete)) == field


@pytest.mark.parametrize("number", ["NaN", "Infinity", "1e999"])
def test_number_that_json_does_not_have_is_refused(client, number):
    body = json.dumps(SESSION).replace("3830", number)

    assert refused_field(client.post("/predict", content=body, headers=JSON)) == "productrelated_duration"


@pytest.mark.parametrize("new", [{"browser": 999}, {"traffictype": 21}, {"month": "Jan"}])
def test_category_without_data_is_accepted(client, new):
    assert client.post("/predict", json=SESSION | new).status_code == 200


def test_huge_request_is_refused(client):
    assert client.post("/predict", content=b" " * 1_000_000, headers=JSON).status_code == 413


def test_simultaneous_predictions_do_not_break_the_warning_filters(client):
    """Without model_lock they can empty this list, and then every prediction prints 200 warnings."""
    before = len(warnings.filters)
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)  # switch threads all the time, so that a rare clash happens now
    try:
        with ThreadPoolExecutor(8) as executor:
            answers = list(executor.map(lambda _: client.post("/predict", json=SESSION).json(), range(100)))
    finally:
        sys.setswitchinterval(interval)

    assert all(answer == answers[0] for answer in answers)
    assert len(warnings.filters) == before
