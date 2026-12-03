from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_races_and_prediction():
    races = client.get("/api/races").json()
    assert races, "no races"
    race = races[0]
    p = client.get(f"/api/predict/{race['raceId']}").json()
    probs = [e["win_probability"] for e in p["entries"]]
    assert abs(sum(probs) - 1) < 0.01
    assert probs == sorted(probs, reverse=True)


def test_completed_race_is_out_of_sample():
    done = next(r for r in client.get("/api/races").json() if r["completed"])
    p = client.get(f"/api/predict/{done['raceId']}?mode=post").json()
    assert p["source"].startswith("Out-of-sample")
    assert p["actual_winner"]


def test_what_if_and_validation():
    race = client.get("/api/races").json()[0]
    p = client.get(f"/api/predict/{race['raceId']}?mode=pre").json()
    order = [e["driverId"] for e in p["entries"]]
    w = client.post(f"/api/predict/{race['raceId']}/what-if", json={"grid_order": order})
    assert w.status_code == 200
    assert w.json()["entries"][0]["grid"] is not None
    bad = client.post(f"/api/predict/{race['raceId']}/what-if", json={"grid_order": order[:-1]})
    assert bad.status_code == 422


def test_unknown_race():
    assert client.get("/api/predict/999999").status_code == 404


def test_metrics_counts_requests():
    m = client.get("/metrics").json()
    assert m["requests"] > 0 and m["latency_ms_p50"] is not None
