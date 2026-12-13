import os
import tempfile

os.environ.setdefault("SMARTPOS_DB", os.path.join(tempfile.mkdtemp(), "test.db"))
os.environ["SMARTPOS_FACE_ENGINE"] = "simulated"

import numpy as np
import pytest
from fastapi.testclient import TestClient

from smartpos import inventory, main, menu
from smartpos.menu import ID


@pytest.fixture(scope="module")
def client():
    with TestClient(main.app) as c:
        yield c


def _qty(client, key):
    return next(i["qty"] for g in client.get("/api/stock").json()["groups"] for i in g["items"] if i["key"] == key)


def _set(client, key, qty):
    assert client.post(f"/api/stock/{key}", json={"qty": qty}).status_code == 200


def _order(client, name, **extra):
    return client.post("/api/checkout", json={"items": [{"product_id": ID[name], "qty": 1}], **extra})


def _menu_item(client, name, **params):
    return next(p for p in client.get("/api/kiosk/menu", params=params).json()["products"] if p["id"] == ID[name])


def test_every_drink_and_extra_has_a_recipe_with_known_ingredients():
    for m in menu.ITEMS:
        if m.category == "food":
            continue
        recipe = inventory.recipe(m.id)
        assert recipe, m.name
        assert set(recipe) <= set(inventory.NAMES), m.name


def test_order_uses_up_ingredients_and_plant_milk_for_milk_free_guest(client):
    milk, oat, cups = _qty(client, "milk"), _qty(client, "oat_milk"), _qty(client, "cups")
    assert _order(client, "Латте 0,3 л").status_code == 200
    assert _qty(client, "milk") == pytest.approx(milk - 0.24) and _qty(client, "cups") == cups - 1
    assert _order(client, "Латте 0,3 л", customer_id=6).status_code == 200   # гость 6 без молока
    assert _qty(client, "milk") == pytest.approx(milk - 0.24)
    assert _qty(client, "oat_milk") == pytest.approx(oat - 0.24)


def test_drink_without_ingredients_is_unavailable_everywhere_until_restocked(client):
    before = _qty(client, "milk")
    _set(client, "milk", 0)
    try:
        assert _menu_item(client, "Латте 0,3 л")["out"] and not _menu_item(client, "Американо 0,3 л")["out"]
        assert not _menu_item(client, "Латте 0,3 л", customer_id=6)["out"]   # на растительном молоке можно
        assert "Латте 0,3 л" in client.get("/api/stock").json()["unavailable"]
        suggested = client.post("/api/kiosk/suggest", json={"customer_id": 1}).json()["drinks"]
        assert all(not _menu_item(client, menu.META[d["product_id"]].name)["out"] for d in suggested)
        r = _order(client, "Латте 0,3 л")
        assert r.status_code == 409 and "Молоко" in r.json()["detail"]
        assert client.post("/api/stock/milk", json={"delta": 10}).json()["qty"] == 10
        assert _order(client, "Латте 0,3 л").status_code == 200
    finally:
        _set(client, "milk", before)


def test_pastry_cannot_be_oversold_and_can_be_restocked(client):
    assert client.post("/api/stock/pastry/11", json={"qty": 1}).status_code == 200
    two = {"items": [{"product_id": 11, "qty": 2}]}
    assert client.post("/api/checkout", json=two).status_code == 409
    assert client.post("/api/stock/pastry/11", json={"delta": 6}).json()["qty"] == 7
    assert client.post("/api/checkout", json=two).status_code == 200
    assert client.post("/api/stock/pastry/101", json={"qty": 1}).status_code == 404
    assert client.post("/api/stock/milk", json={}).status_code == 400
    assert client.post("/api/stock/milk", json={"qty": -1}).status_code == 422


def test_phone_registration_then_recognised_on_the_tablet(client):
    form = {"name": "Телефонный Гость", "phone": "+7 701 555 44 33", "consent": "true", "diet": "nuts"}
    assert client.post("/api/join", data={**form, "consent": "false"}).status_code == 400
    assert client.post("/api/join", data={**form, "name": "<img src=x>"}).status_code == 400
    assert client.post("/api/join", data={**form, "phone": "12"}).status_code == 400
    r = client.post("/api/join", data=form)
    assert r.status_code == 200 and r.json()["bonus"] == 200
    assert client.post("/api/join", data={**form, "phone": "8 701 555 44 33"}).status_code == 409   # тот же номер
    cid = next(c["id"] for c in client.get("/api/customers").json() if c["name"] == "Телефонный Гость")
    found = client.post("/api/simulate-scan", json={"customer_id": cid}).json()
    assert found["matched"] and found["customer"]["diet"] == ["nuts"]


def test_join_link_and_qr_point_to_the_registration_page(client, monkeypatch):
    assert client.get("/api/join-link", headers={"host": "localhost:8011"}).json()["qr"] is False
    monkeypatch.setattr(main, "PUBLIC_URL", "https://coffee.example.kz")
    link = client.get("/api/join-link").json()
    assert link["url"] == "https://coffee.example.kz/join"
    cv2 = pytest.importorskip("cv2")
    img = cv2.imdecode(np.frombuffer(client.get("/api/join-qr.png").content, np.uint8), cv2.IMREAD_GRAYSCALE)
    assert cv2.QRCodeDetector().detectAndDecode(img)[0] == link["url"]


def test_staff_password_closes_staff_screens_but_not_guest_ones(client, monkeypatch):
    monkeypatch.setattr(main, "STAFF_PASSWORD", "test-only")
    for path in ("/staff", "/queue", "/barista", "/dashboard", "/api/queue", "/api/stock", "/api/customers"):
        assert client.get(path).status_code == 401, path
        assert client.get(path, auth=("x", "test-only")).status_code == 200, path
    for path in ("/kiosk", "/join", "/board", "/api/state", "/api/kiosk/menu", "/api/join-link"):
        assert client.get(path).status_code == 200, path
