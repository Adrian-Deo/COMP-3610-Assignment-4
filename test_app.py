import pytest
import uuid
from fastapi.testclient import TestClient

import app as api_module

@pytest.fixture(scope="module")
def client():
    with TestClient(api_module.app) as c:
        yield c


VALID_TRIP = {
    "VendorID": 2,
    "tpep_pickup_datetime": "2024-01-15 10:30:00",
    "tpep_dropoff_datetime": "2024-01-15 10:45:00",
    "passenger_count": 1,
    "trip_distance": 3.2,
    "RatecodeID": 1,
    "store_and_fwd_flag": "N",
    "PULocationID": 186,
    "DOLocationID": 43,
    "payment_type": 1,
    "fare_amount": 12.5,
    "extra": 0.0,
    "mta_tax": 0.5,
    "tolls_amount": 0.0,
    "improvement_surcharge": 0.3,
    "total_amount": 15.3,
    "congestion_surcharge": 0.0,
    "Airport_fee": 0.0,
}



# Root & Docs accessibility

def test_root_endpoint_is_reachable(client):
    """should return 200 and a message field."""
    response = client.get("/")
    assert response.status_code == 200
    assert "message" in response.json()


def test_swagger_ui_is_accessible(client):
    """GET /docs should return 200 with HTML content."""
    response = client.get("/docs")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]


# Health check

def test_health_check_returns_200(client):
    """Health endpoint must return HTTP 200."""
    response = client.get("/health")
    assert response.status_code == 200


def test_health_check_status_is_healthy(client):
    """'status' field must be 'healthy'."""
    data = client.get("/health").json()
    assert data["status"] == "healthy"


def test_health_check_model_loaded(client):
    """'model_loaded' must be True once the lifespan has run."""
    data = client.get("/health").json()
    assert data["model_loaded"] is True


def test_health_check_has_all_required_fields(client):
    """Response must include status, model_loaded, model_version, uptime_seconds."""
    data = client.get("/health").json()
    assert "status" in data
    assert "model_loaded" in data
    assert "model_version" in data
    assert "uptime_seconds" in data


def test_health_check_uptime_is_non_negative(client):
    """uptime_seconds must be a non-negative number."""
    data = client.get("/health").json()
    assert isinstance(data["uptime_seconds"], (int, float))
    assert data["uptime_seconds"] >= 0


# Model info

def test_model_info_returns_200(client):
    """GET /model/info must return HTTP 200."""
    response = client.get("/model/info")
    assert response.status_code == 200


def test_model_info_has_required_fields(client):
    """Response must contain all required metadata keys."""
    data = client.get("/model/info").json()
    required_keys = {
        "model_name", "model_type", "model_version",
        "feature_names", "feature_count", "training_dataset", "training_metrics",
    }
    assert required_keys.issubset(data.keys())


def test_model_info_feature_count_matches_list(client):
    """feature_count must equal len(feature_names)."""
    data = client.get("/model/info").json()
    assert data["feature_count"] == len(data["feature_names"])


def test_model_info_training_metrics_present(client):
    """training_metrics must include mae, rmse, r2."""
    metrics = client.get("/model/info").json()["training_metrics"]
    for key in ("mae", "rmse", "r2"):
        assert key in metrics


def test_model_info_version_matches_health(client):
    """model_version in /model/info must match /health."""
    info_version = client.get("/model/info").json()["model_version"]
    health_version = client.get("/health").json()["model_version"]
    assert info_version == health_version


# Single prediction

def test_predict_valid_input_returns_200(client):
    """POST /predict with valid data must return HTTP 200."""
    response = client.post("/predict", json=VALID_TRIP)
    assert response.status_code == 200


def test_predict_response_contains_tip_amount(client):
    """Response must include 'tip_amount' as a float."""
    data = client.post("/predict", json=VALID_TRIP).json()
    assert "tip_amount" in data
    assert isinstance(data["tip_amount"], float)


def test_predict_tip_amount_rounded_to_2dp(client):
    """tip_amount must be rounded to exactly 2 decimal places."""
    tip = client.post("/predict", json=VALID_TRIP).json()["tip_amount"]
    assert tip == round(tip, 2)


def test_predict_response_contains_prediction_id(client):
    """Response must include a valid UUID prediction_id."""
    data = client.post("/predict", json=VALID_TRIP).json()
    assert "prediction_id" in data
    uuid.UUID(data["prediction_id"])


def test_predict_response_contains_model_version(client):
    """Response must include model_version string."""
    data = client.post("/predict", json=VALID_TRIP).json()
    assert "model_version" in data
    assert isinstance(data["model_version"], str)


def test_predict_each_call_gets_unique_prediction_id(client):
    """Two identical requests must produce different prediction_ids."""
    id1 = client.post("/predict", json=VALID_TRIP).json()["prediction_id"]
    id2 = client.post("/predict", json=VALID_TRIP).json()["prediction_id"]
    assert id1 != id2


# Batch prediction

def test_batch_predict_returns_200(client):
    """POST /predict/batch with valid records must return HTTP 200."""
    payload = {"records": [VALID_TRIP, VALID_TRIP, VALID_TRIP]}
    response = client.post("/predict/batch", json=payload)
    assert response.status_code == 200


def test_batch_predict_count_matches_input(client):
    """'count' in response must equal the number of records sent."""
    payload = {"records": [VALID_TRIP] * 5}
    data = client.post("/predict/batch", json=payload).json()
    assert data["count"] == 5


def test_batch_predict_all_records_succeed(client):
    """With all-valid records, success_count must equal count."""
    payload = {"records": [VALID_TRIP, VALID_TRIP]}
    data = client.post("/predict/batch", json=payload).json()
    assert data["success_count"] == data["count"]
    assert data["error_count"] == 0


def test_batch_predict_results_have_tip_amounts(client):
    """Every successful result must carry a tip_amount float."""
    payload = {"records": [VALID_TRIP, VALID_TRIP]}
    results = client.post("/predict/batch", json=payload).json()["predictions"]
    for result in results:
        assert result["error"] is None
        assert isinstance(result["tip_amount"], float)


def test_batch_predict_results_are_indexed(client):
    """Results must include 0-based index values."""
    payload = {"records": [VALID_TRIP, VALID_TRIP, VALID_TRIP]}
    results = client.post("/predict/batch", json=payload).json()["predictions"]
    indices = [r["index"] for r in results]
    assert indices == [0, 1, 2]


# Validation: missing required fields

def test_predict_missing_trip_distance_returns_422(client):
    """Omitting required 'trip_distance' must return HTTP 422."""
    payload = {k: v for k, v in VALID_TRIP.items() if k != "trip_distance"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_missing_fare_amount_returns_422(client):
    """Omitting required 'fare_amount' must return HTTP 422."""
    payload = {k: v for k, v in VALID_TRIP.items() if k != "fare_amount"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_missing_pickup_datetime_returns_422(client):
    """Omitting 'tpep_pickup_datetime' must return HTTP 422."""
    payload = {k: v for k, v in VALID_TRIP.items() if k != "tpep_pickup_datetime"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_missing_total_amount_returns_422(client):
    """Omitting required 'total_amount' must return HTTP 422."""
    payload = {k: v for k, v in VALID_TRIP.items() if k != "total_amount"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_empty_body_returns_422(client):
    """An empty JSON body must return HTTP 422."""
    response = client.post("/predict", json={})
    assert response.status_code == 422


# Validation: wrong data types

def test_predict_string_for_trip_distance_returns_422(client):
    """String where float expected must return HTTP 422."""
    payload = {**VALID_TRIP, "trip_distance": "three miles"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_string_for_vendor_id_returns_422(client):
    """String where int expected (VendorID) must return HTTP 422."""
    payload = {**VALID_TRIP, "VendorID": "two"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_null_for_fare_amount_returns_422(client):
    """null/None for a required float field must return HTTP 422."""
    payload = {**VALID_TRIP, "fare_amount": None}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_invalid_store_flag_returns_422(client):
    """store_and_fwd_flag only accepts 'Y' or 'N'; anything else : 422."""
    payload = {**VALID_TRIP, "store_and_fwd_flag": "X"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


#Validation: out-of-range values

def test_predict_negative_trip_distance_returns_422(client):
    """trip_distance must be > 0; a negative value must return 422."""
    payload = {**VALID_TRIP, "trip_distance": -1.0}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_zero_trip_distance_returns_422(client):
    """trip_distance=0 violates gt=0 constraint : 422."""
    payload = {**VALID_TRIP, "trip_distance": 0.0}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_vendor_id_out_of_range_returns_422(client):
    """VendorID must be 1 or 2; value 3 must return 422."""
    payload = {**VALID_TRIP, "VendorID": 3}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_passenger_count_too_high_returns_422(client):
    """passenger_count > 9 must return 422."""
    payload = {**VALID_TRIP, "passenger_count": 10}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_fare_amount_exceeds_max_returns_422(client):
    """fare_amount > 500 must return 422."""
    payload = {**VALID_TRIP, "fare_amount": 501.0}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_location_id_out_of_range_returns_422(client):
    """PULocationID > 265 must return 422."""
    payload = {**VALID_TRIP, "PULocationID": 266}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_payment_type_out_of_range_returns_422(client):
    """payment_type > 6 must return 422."""
    payload = {**VALID_TRIP, "payment_type": 7}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


# Edge cases

def test_predict_minimum_valid_trip_distance(client):
    """Smallest positive trip distance (0.01 mi) must succeed."""
    payload = {**VALID_TRIP, "trip_distance": 0.01}
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert "tip_amount" in response.json()


def test_predict_extreme_but_valid_fare_amount(client):
    """fare_amount at the top of the allowed range ($499) must succeed."""
    payload = {**VALID_TRIP, "fare_amount": 499.0, "total_amount": 499.0}
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert "tip_amount" in response.json()


def test_predict_dropoff_before_pickup_returns_422(client):
    """dropoff before pickup violates cross-field validator : 422."""
    payload = {
        **VALID_TRIP,
        "tpep_pickup_datetime":  "2024-01-15 10:45:00",
        "tpep_dropoff_datetime": "2024-01-15 10:30:00",
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_dropoff_equal_to_pickup_returns_422(client):
    """dropoff == pickup violates 'strictly after' rule : 422."""
    payload = {
        **VALID_TRIP,
        "tpep_pickup_datetime":  "2024-01-15 10:30:00",
        "tpep_dropoff_datetime": "2024-01-15 10:30:00",
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_batch_predict_exceeds_100_records_returns_422(client):
    """Sending 101 records to /predict/batch must return 422."""
    payload = {"records": [VALID_TRIP] * 101}
    response = client.post("/predict/batch", json=payload)
    assert response.status_code == 422


def test_batch_predict_empty_records_returns_422(client):
    """Edge: batch with 0 records violates min_length=1 : 422."""
    payload = {"records": []}
    response = client.post("/predict/batch", json=payload)
    assert response.status_code == 422


def test_predict_maximum_passenger_count(client):
    """Edge: passenger_count=9 (boundary) must succeed."""
    payload = {**VALID_TRIP, "passenger_count": 9}
    response = client.post("/predict", json=payload)
    assert response.status_code == 200


def test_predict_zero_passenger_count(client):
    """Edge: passenger_count=0 is allowed (ge=0) and must succeed."""
    payload = {**VALID_TRIP, "passenger_count": 0}
    response = client.post("/predict", json=payload)
    assert response.status_code == 200


def test_predict_weekend_trip(client):
    """Edge: a trip on a weekend should succeed (is_weekend flag path)."""
    payload = {
        **VALID_TRIP,
        "tpep_pickup_datetime":  "2024-01-20 14:00:00",   
        "tpep_dropoff_datetime": "2024-01-20 14:20:00",
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200


def test_predict_airport_trip(client):
    """Edge: Airport_fee set (JFK/LGA pickup) must succeed."""
    payload = {**VALID_TRIP, "Airport_fee": 1.75}
    response = client.post("/predict", json=payload)
    assert response.status_code == 200


# Validatioin: schema 

def test_predict_response_schema_types(client):
    """All response fields must have the correct types."""
    data = client.post("/predict", json=VALID_TRIP).json()
    assert isinstance(data["tip_amount"], float)
    assert isinstance(data["prediction_id"], str)
    assert isinstance(data["model_version"], str)


def test_batch_response_schema_types(client):
    """BatchResponse fields must have correct types."""
    data = client.post("/predict/batch", json={"records": [VALID_TRIP]}).json()
    assert isinstance(data["predictions"], list)
    assert isinstance(data["count"], int)
    assert isinstance(data["success_count"], int)
    assert isinstance(data["error_count"], int)


def test_422_error_has_detail_field(client):
    """Validation errors must include a 'detail' field."""
    payload = {**VALID_TRIP, "trip_distance": -1.0}
    data = client.post("/predict", json=payload).json()
    assert "detail" in data
