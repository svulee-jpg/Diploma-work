import os
import tempfile

os.environ["SMARTPOS_DB"] = os.path.join(tempfile.mkdtemp(), "test.db")
os.environ["SMARTPOS_FACE_ENGINE"] = "simulated"

import pytest
from fastapi.testclient import TestClient

from smartpos.main import app
from smartpos.menu import ID


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_known_guest_is_recognised(client):
    r = client.post("/api/simulate-scan", json={"customer_id": 1}).json()
    assert r["matched"] and r["customer"]["name"] == "Сауле"
    assert r["customer"]["favorite_drink"]["name"] == "Капучино 0,3 л"


def test_all_guests_recognised_and_strangers_rejected(client):
    ids = [c["id"] for c in client.get("/api/customers").json()]
    hits = sum(client.post("/api/simulate-scan", json={"customer_id": i}).json()["customer"]["id"] == i for i in ids)
    assert hits == len(ids)
    assert not any(client.post("/api/simulate-scan", json={}).json()["matched"] for _ in range(20))


def test_recommendations_have_probabilities(client):
    r = client.post("/api/recommend", json={"customer_id": 1, "hour": 9}).json()
    assert r["recommendations"] and all(0 <= x["probability"] <= 1 for x in r["recommendations"])
    assert r["script"].startswith("Здравствуйте, Сауле")


def test_cold_start_registration_requires_consent_and_then_recognises(client):
    scan = client.post("/api/simulate-scan", json={}).json()
    assert not scan["matched"]
    body = {"scan_id": scan["scan_id"], "name": "Тест", "phone": "+77001112233"}
    assert client.post("/api/register", json={**body, "consent": False}).status_code == 400
    c = client.post("/api/register", json={**body, "consent": True}).json()
    assert c["bonus"] == 200
    again = client.post("/api/simulate-scan", json={"customer_id": c["id"]}).json()
    assert again["matched"] and again["customer"]["id"] == c["id"]


def test_checkout_bonus_math_and_withdrawal_of_consent(client):
    start = client.post("/api/simulate-scan", json={"customer_id": 1}).json()["customer"]["bonus"]
    r = client.post("/api/checkout", json={"customer_id": 1, "items": [{"product_id": ID["Капучино 0,3 л"]}, {"product_id": 12}],
                                            "redeem": 100}).json()
    assert r["gross"] == 2790 and r["redeemed"] == 100 and r["to_pay"] == 2690 and r["earned"] == 134
    assert r["customer"]["bonus"] == start - 100 + 134
    client.delete("/api/customers/1/biometrics")
    assert not client.post("/api/simulate-scan", json={"customer_id": 1}).json()["matched"]


# ---------- киоск: сезон, праздники, акции ----------
def test_context_season_holiday_and_daypart():
    from smartpos.context import make_context
    c = make_context("2026-12-14", 9)
    assert c["season"] == "winter" and c["daypart"] == "morning"
    assert c["holiday"]["name"] == "День Независимости" and c["holiday"]["days_left"] == 2
    assert make_context("2026-07-15", 14)["holiday"] is None


def test_kiosk_menu_hides_out_of_season_and_applies_promos(client):
    autumn = client.get("/api/kiosk/menu", params={"date": "2026-10-10", "hour": 9}).json()
    names = {p["name"]: p for p in autumn["products"]}
    assert "Вареная сгущенка-тыква" in names and "Глинтвейн" not in names
    assert names["Капучино 0,3 л"]["price"] == 1010 and names["Капучино 0,3 л"]["old_price"] == 1190  # −15% утром
    winter = client.get("/api/kiosk/menu", params={"date": "2026-12-20", "hour": 14}).json()
    assert "Глинтвейн" in {p["name"] for p in winter["products"]}


def test_kiosk_suggestions_known_guest_vs_new_guest(client):
    known = client.post("/api/kiosk/suggest", json={"customer_id": 1, "date": "2026-10-10", "hour": 9}).json()
    assert known["greeting"]["hello"] == "Доброе утро, Сауле!"
    assert known["drinks"][0]["name"] == "Капучино 0,3 л" and known["drinks"][0]["is_usual"]
    guest = client.post("/api/kiosk/suggest", json={"date": "2026-07-15", "hour": 14}).json()
    assert guest["greeting"]["hello"] == "Добрый день!" and len(guest["drinks"]) == 3
    assert not any(d["is_usual"] for d in guest["drinks"])
    xmas = client.post("/api/kiosk/suggest", json={"date": "2026-12-30", "hour": 19}).json()
    assert "Глинтвейн" in [d["name"] for d in xmas["drinks"]]


def test_promo_checkout_is_priced_on_server(client):
    r = client.post("/api/checkout", json={"customer_id": None, "items": [{"product_id": ID["Капучино 0,3 л"]}], "apply_promos": True,
                                            "date": "2026-10-10", "hour": 9}).json()
    assert r["gross"] == 1010


# ---------- очередь заказов ----------
def test_order_goes_through_queue_statuses(client):
    r = client.post("/api/checkout", json={"customer_id": 2, "items": [{"product_id": ID["Латте 0,3 л"]}, {"product_id": 14}],
                                            "source": "kiosk"}).json()
    oid, ticket = r["order_id"], r["ticket"]
    mine = next(o for o in client.get("/api/queue").json() if o["id"] == oid)
    assert mine["status"] == "new" and mine["source"] == "kiosk" and mine["customer"] == "Айгерим"
    assert {i["name"] for i in mine["items"]} == {"Латте 0,3 л", "Печенье"}
    assert client.post(f"/api/orders/{oid}/status", json={"status": "ready"}).status_code == 409  # нельзя перепрыгнуть
    for s in ("preparing", "ready"):
        assert client.post(f"/api/orders/{oid}/status", json={"status": s}).status_code == 200
    board = client.get("/api/board").json()
    assert ticket in board["ready"] and ticket not in board["preparing"]
    assert "Айгерим" not in str(board)                       # на публичном табло нет персональных данных
    client.post(f"/api/orders/{oid}/status", json={"status": "done"})
    assert all(o["id"] != oid for o in client.get("/api/queue").json())


def test_tickets_are_sequential_within_a_day(client):
    a = client.post("/api/checkout", json={"items": [{"product_id": ID["Эспрессо 0,2 л"]}]}).json()["ticket"]
    b = client.post("/api/checkout", json={"items": [{"product_id": ID["Эспрессо 0,2 л"]}]}).json()["ticket"]
    assert b == a + 1


# ---------- дашборд управляющего ----------
def test_dashboard_reflects_live_activity(client):
    before = client.get("/api/dashboard", params={"days": 1}).json()
    r = client.post("/api/checkout", json={"customer_id": 3, "items": [{"product_id": ID["Флэт уайт 0,2 л"]}, {"product_id": 11}],
                                            "shown": [{"product_id": 11, "probability": 0.6}], "source": "kiosk"}).json()
    for s in ("preparing", "ready", "done"):
        client.post(f"/api/orders/{r['order_id']}/status", json={"status": s})
    after = client.get("/api/dashboard", params={"days": 1}).json()
    assert after["kpi"]["orders"] == before["kpi"]["orders"] + 1
    assert after["kpi"]["revenue"] == before["kpi"]["revenue"] + r["gross"]
    assert after["recs"]["shown"] == before["recs"]["shown"] + 1 and after["recs"]["accepted"] == before["recs"]["accepted"] + 1
    assert after["ops"]["completed"] == before["ops"]["completed"] + 1 and after["ops"]["avg_wait_min"] is not None


def test_dashboard_with_simulated_week_has_sane_numbers(client):
    from smartpos.simulate_day import simulate
    simulate(days=3, per_day=25)
    d = client.get("/api/dashboard", params={"days": 7}).json()
    assert len(d["by_day"]) == 7 and d["kpi"]["orders"] >= 25 and d["kpi"]["avg_check"] > 0
    assert 0 <= d["recs"]["rate"] <= 1 and 0 <= d["face"]["rate"] <= 1
    assert d["ops"]["avg_wait_min"] > 0 and d["ops"]["avg_prep_min"] <= d["ops"]["avg_wait_min"]
    assert sum(h["orders"] for h in d["by_hour"]) == d["kpi"]["orders"]
    assert d["insights"] and all(i["level"] in ("ok", "info", "warn", "bad") for i in d["insights"])


# ---------- диетические ограничения (фильтр аллергенов) ----------
def _menu(client, cid=None):
    q = f"?customer_id={cid}" if cid else ""
    return {p["id"]: p for p in client.get(f"/api/kiosk/menu{q}").json()["products"]}


def test_menu_marks_nut_allergy_and_milk_swap(client):
    nuts = _menu(client, 7)          # гость 7: орехи
    assert nuts[12]["diet"]["status"] == "blocked" and nuts[16]["diet"]["status"] == "blocked"
    assert nuts[11]["diet"]["status"] == "ok"
    milk = _menu(client, 6)          # гость 6: молоко
    assert milk[ID["Латте 0,3 л"]]["diet"]["status"] == "swap" and "овсяном" in milk[ID["Латте 0,3 л"]]["diet"]["note"]
    assert milk[13]["diet"]["status"] == "blocked"      # чизкейк: на растительное молоко не заменить
    assert milk[ID["Эспрессо 0,2 л"]]["diet"]["status"] == "ok"
    assert milk[ID["Ванильный пломбир"]]["diet"]["status"] == "blocked"   # молочный коктейль на растительное не заменить
    anon = _menu(client)
    assert all(p["diet"]["status"] == "ok" for p in anon.values())


def test_vegan_excludes_milk_and_eggs(client):
    veg = _menu(client, 10)
    assert veg[11]["diet"]["status"] == "blocked"       # круассан: молоко и яйца
    assert veg[ID["Капучино 0,3 л"]]["diet"]["status"] == "swap"           # капучино можно на растительном
    assert veg[ID["Американо 0,3 л"]]["diet"]["status"] == "ok"             # американо


def test_suggestions_never_include_blocked_items(client):
    for cid in (6, 7, 8, 10, 11):
        diet = client.post("/api/simulate-scan", json={"customer_id": cid}).json()["customer"]["diet"]
        assert diet
        prods = _menu(client, cid)
        sug = client.post("/api/kiosk/suggest", json={"customer_id": cid}).json()["drinks"]
        assert sug and all(prods[d["product_id"]]["diet"]["status"] != "blocked" for d in sug)
        recs = client.post("/api/recommend", json={"customer_id": cid, "hour": 9}).json()["recommendations"]
        assert all(prods[r["product_id"]]["diet"]["status"] == "ok" for r in recs)


def test_checkout_refuses_blocked_item_for_guest_with_allergy(client):
    r = client.post("/api/checkout", json={"customer_id": 7, "items": [{"product_id": 12}]})
    assert r.status_code == 409 and "орехи" in r.json()["detail"]
    ok = client.post("/api/checkout", json={"customer_id": 7, "items": [{"product_id": ID["Американо 0,3 л"]}]})
    assert ok.status_code == 200


def test_register_with_diet_and_update(client):
    scan = client.post("/api/simulate-scan", json={}).json()
    c = client.post("/api/register", json={"scan_id": scan["scan_id"], "name": "Аллергик", "phone": "+77003334455",
                                            "consent": True, "diet": ["gluten", "gluten", "bogus"]}).json()
    assert c["diet"] == ["gluten"]       # дубликаты и неизвестные теги отброшены
    upd = client.put(f"/api/customers/{c['id']}/diet", json={"diet": ["nuts", "milk"]}).json()
    assert upd["diet"] == ["milk", "nuts"]
    assert client.put("/api/customers/99999/diet", json={"diet": []}).status_code == 404


# ---------- меню Espresso Day ----------
def test_menu_is_the_real_espresso_day_catalog(client):
    r = client.get("/api/kiosk/menu", params={"date": "2026-07-15", "hour": 14}).json()
    by = {p["name"]: p for p in r["products"]}
    assert by["Латте 0,4 л"]["price"] == 1290 and by["Фраппучино"]["price"] == 1790
    assert by["Латте 0,4 л"]["group"] == "coffee" and by["Klassikalyq"]["vol"] == "0,4 л"
    assert {g["key"] for g in r["groups"]} >= {"coffee", "icecoffee", "lemonade", "food", "extra"}
    assert all(p["group"] in {g["key"] for g in r["groups"]} for p in r["products"])
    assert not any(n in by for n in ("Тыквенный латте", "Новогодний раф", "Айс-латте"))   # старые тестовые позиции убраны


def test_menu_names_unique_and_legacy_history_is_remapped():
    from smartpos import menu
    assert len(menu.ID) == len(menu.ITEMS)
    import sqlite3
    from smartpos.db import DB_PATH
    con = sqlite3.connect(DB_PATH)
    old = con.execute("SELECT COUNT(*) FROM products WHERE id<=10").fetchone()[0]
    dangling = con.execute("SELECT COUNT(*) FROM order_items oi LEFT JOIN products p ON p.id=oi.product_id WHERE p.id IS NULL").fetchone()[0]
    assert old == 0 and dangling == 0


def test_ensure_catalog_migrates_a_legacy_database():
    import sqlite3
    from smartpos import menu
    from smartpos.db import SCHEMA
    con = sqlite3.connect(":memory:")
    con.executescript(SCHEMA)
    con.execute("INSERT INTO products VALUES (3,'Капучино 300 мл','drink',1400,999,NULL)")
    con.execute("INSERT INTO products VALUES (11,'Круассан','food',1100,5,3.0)")
    con.execute("INSERT INTO orders (id,ts,total) VALUES (1,'2026-01-01T09:00:00',1400)")
    con.execute("INSERT INTO order_items VALUES (1,3,1)")
    menu.ensure_catalog(con)
    menu.ensure_catalog(con)   # повторный запуск ничего не ломает
    assert con.execute("SELECT product_id FROM order_items").fetchone()[0] == menu.ID["Капучино 0,3 л"]
    assert con.execute("SELECT COUNT(*) FROM products WHERE id=3").fetchone()[0] == 0
    assert con.execute("SELECT stock FROM products WHERE id=11").fetchone()[0] == 5   # выпечку не трогаем


def test_extras_are_sold_but_never_recommended_as_food(client):
    syrup = ID["Сироп"]
    r = client.post("/api/checkout", json={"customer_id": 1, "items": [
        {"product_id": ID["Капучино 0,3 л"]}, {"product_id": syrup}]})
    assert r.status_code == 200
    recs = client.post("/api/recommend", json={"customer_id": 1, "drink_id": ID["Капучино 0,3 л"], "hour": 9}).json()["recommendations"]
    assert syrup not in {x["product_id"] for x in recs}
    from smartpos.db import connect
    from smartpos.recommender import load_orders
    assert all(syrup not in o.food for o in load_orders(connect()))
