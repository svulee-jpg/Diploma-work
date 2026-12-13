"""FastAPI-бэкенд Smart POS: идентификация гостя, карточка, подсказки ИИ, регистрация, оплата, склад."""
import base64
import hmac
import json
import os
import re
import secrets
from collections import defaultdict
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import collect
from . import context as ctxmod
from . import diet as dietmod
from . import inventory
from . import menu as menumod
from .db import DB_PATH, connect
from .faces import FaceIndex, SimulatedEngine, make_engine
from .recommender import Order, Recommender, daypart, load_orders

DEMO = os.environ.get("SMARTPOS_DEMO") == "1"   # публичная демо-версия: вымышленные данные, без реальной биометрии
WELCOME_BONUS = 200
CASHBACK = 0.05
FRONTEND = Path(__file__).resolve().parent.parent.parent / "frontend"
PUBLIC_URL = os.environ.get("SMARTPOS_PUBLIC_URL", "").rstrip("/")   # адрес, по которому сервер виден с телефона гостя
STAFF_PASSWORD = os.environ.get("SMARTPOS_STAFF_PASSWORD")            # если задан, экраны и данные кофейни под паролем
STAFF_PATHS = ("/staff", "/barista", "/queue", "/dashboard", "/api/queue", "/api/orders", "/api/stock",
               "/api/dashboard", "/api/metrics", "/api/customers")
MAX_PHOTO = 8 * 1024 * 1024


class State:
    rec = Recommender()
    index = FaceIndex()
    engine = make_engine()
    scans: dict[str, np.ndarray] = {}  # незарегистрированные снимки живут только в памяти


S = State()
collect.engine_provider = lambda: S.engine


def _ensure_catalog() -> None:
    """Меню Espresso Day записывается в уже существующую БД, история чеков сохраняется."""
    con = connect()
    menumod.ensure_catalog(con)
    inventory.ensure(con)
    con.close()


def _train() -> None:
    _ensure_catalog()
    con = connect()
    food = [r["id"] for r in con.execute("SELECT id FROM products WHERE category='food'")]
    S.rec.fit(load_orders(con), food)
    S.index.rebuild(con)
    con.close()


@asynccontextmanager
async def lifespan(_: FastAPI):
    if not DB_PATH.exists() or not connect().execute("SELECT 1 FROM customers").fetchone():
        from .synth import generate
        generate()
        if DEMO:  # публичное демо: сразу наполняем дашборд смоделированной активностью (две недели)
            from .simulate_day import simulate
            simulate(days=7, per_day=45)
            simulate(days=7, per_day=40, seed=12, offset=7)
    _train()
    yield


app = FastAPI(title="Smart POS & Loyalty", lifespan=lifespan)

DEMO_PASSWORD = os.environ.get("SMARTPOS_DEMO_PASSWORD")


def _password_ok(request: Request, password: str) -> bool:
    header = request.headers.get("authorization", "")
    if not header.startswith("Basic "):
        return False
    try:
        _user, _, pw = base64.b64decode(header[6:]).decode().partition(":")
        return hmac.compare_digest(pw.encode(), password.encode())
    except Exception:
        return False


@app.middleware("http")
async def passwords(request: Request, call_next):
    """HTTP Basic (логин любой): SMARTPOS_DEMO_PASSWORD закрывает всё демо, SMARTPOS_STAFF_PASSWORD только кофейню."""
    path = request.url.path
    if path != "/healthz":   # проверка живости для хостинга: данных не отдаёт, пароль не нужен
        if DEMO_PASSWORD:
            if not _password_ok(request, DEMO_PASSWORD):
                return Response(status_code=401, headers={"WWW-Authenticate": 'Basic realm="Smart POS demo"'})
        elif STAFF_PASSWORD and path.startswith(STAFF_PATHS) and not _password_ok(request, STAFF_PASSWORD):
            return Response(status_code=401, headers={"WWW-Authenticate": 'Basic realm="Smart POS staff"'})
    return await call_next(request)


# ---------- вспомогательное ----------
def _products(con) -> dict[int, dict]:
    out = {}
    for r in con.execute("SELECT * FROM products"):
        p = dict(r)
        m = menumod.META.get(p["id"])
        p["group"], p["vol"] = (m.group, m.vol) if m else (p["category"], "")
        out[p["id"]] = p
    return out


def _diet(con, cid: int | None) -> list[str]:
    """Диетические ограничения гостя (пусто для анонима)."""
    if not cid:
        return []
    row = con.execute("SELECT diet FROM customers WHERE id=?", (cid,)).fetchone()
    return json.loads(row["diet"]) if row and row["diet"] else []


def _plant_milk(prods: dict[int, dict], diet: list[str], pids) -> set[int]:
    """Какие из позиций этому гостю нужно готовить на растительном молоке."""
    return {pid for pid in pids if dietmod.check(prods[pid], diet)["status"] == "swap"}


def _out_of_stock(have: dict[str, float], prods: dict[int, dict], diet: list[str], pid: int) -> bool:
    need = inventory.requirements([(pid, 1)], _plant_milk(prods, diet, [pid]))
    return bool(inventory.missing(have, need))


def _history(con, cid: int) -> list[Order]:
    return [o for o in load_orders(con) if o.customer_id == cid]


def customer_view(con, cid: int) -> dict:
    c = con.execute("SELECT * FROM customers WHERE id=?", (cid,)).fetchone()
    if not c:
        raise HTTPException(404, "Гость не найден")
    hist = _history(con, cid)
    prods = _products(con)
    fav = None
    drinks = [o.drink for o in hist if o.drink]
    if drinks:
        top = max(set(drinks), key=drinks.count)
        fav = {"product_id": top, "name": prods[top]["name"], "share": drinks.count(top) / len(drinks)}
    return {
        "id": c["id"], "name": c["name"], "bonus": c["bonus"], "visits": len(hist),
        "prefs": json.loads(c["prefs"]), "diet": json.loads(c["diet"] or "[]"), "favorite_drink": fav,
        "last_visit": hist[-1].ts.isoformat() if hist else None,
        "biometrics": bool(con.execute("SELECT 1 FROM embeddings WHERE customer_id=?", (cid,)).fetchone()),
    }


def _identify(vec: np.ndarray, con) -> dict:
    cid, score = S.index.search(vec)
    con.execute("INSERT INTO scan_log (ts,matched,score) VALUES (?,?,?)",
                (datetime.now().isoformat(), int(cid is not None), score))
    con.commit()
    if cid is not None:
        return {"matched": True, "score": round(score, 3), "customer": customer_view(con, cid), "scan_id": None}
    scan_id = secrets.token_hex(8)
    S.scans[scan_id] = vec
    return {"matched": False, "score": round(score, 3), "customer": None, "scan_id": scan_id}


# ---------- API ----------
app.include_router(collect.router)


@app.get("/healthz")
def healthz():
    return {"ok": True}


class SimScan(BaseModel):
    customer_id: int | None = None


@app.get("/api/state")
def state():
    con = connect()
    return {"engine": S.engine.name, "demo": DEMO, "products": list(_products(con).values()),
            "groups": menumod.groups_payload(),
            "welcome_bonus": WELCOME_BONUS, "cashback": CASHBACK, "staff_protected": bool(STAFF_PASSWORD)}


@app.get("/api/customers")
def customers():
    con = connect()
    return [dict(r) for r in con.execute("SELECT id, name FROM customers WHERE consent=1 ORDER BY id")]


@app.post("/api/simulate-scan")
def simulate_scan(body: SimScan):
    """Демо без камеры: «снимок» существующего гостя (или незнакомца, если customer_id не задан)."""
    if not isinstance(S.engine, SimulatedEngine):
        raise HTTPException(400, "Симуляция доступна только с SMARTPOS_FACE_ENGINE=simulated")
    con = connect()
    base = None
    if body.customer_id is not None:
        row = con.execute("SELECT vec FROM embeddings WHERE customer_id=?", (body.customer_id,)).fetchone()
        base = np.frombuffer(row["vec"], dtype="float32") if row else None
    return _identify(S.engine.capture(base if base is not None else S.engine.new_person()), con)


@app.post("/api/scan")
async def scan(image: UploadFile = File(...)):
    """Реальное распознавание по кадру с веб-камеры (SMARTPOS_FACE_ENGINE=insightface)."""
    if isinstance(S.engine, SimulatedEngine):
        raise HTTPException(400, "Включите SMARTPOS_FACE_ENGINE=insightface для распознавания по фото")
    vec = S.engine.embed(await image.read())
    if vec is None:
        raise HTTPException(422, "Лицо в кадре не найдено")
    return _identify(vec, connect())


class RecRequest(BaseModel):
    customer_id: int | None = None
    drink_id: int | None = None
    hour: int | None = None


@app.post("/api/recommend")
def recommend(body: RecRequest):
    con = connect()
    prods = _products(con)
    now = datetime.now()
    hour = body.hour if body.hour is not None else now.hour
    hist = _history(con, body.customer_id) if body.customer_id else []
    drink = body.drink_id
    if drink is None and hist:
        drinks = [o.drink for o in hist if o.drink]
        drink = max(set(drinks), key=drinks.count) if drinks else None
    diet = _diet(con, body.customer_id)
    recs = S.rec.recommend(hist, drink, hour, prods, now, top_k=len(prods))
    recs = [r for r in recs if dietmod.check(prods[r["product_id"]], diet)["status"] == "ok"][:3]
    script = None
    if recs:
        top, name = recs[0], None
        if body.customer_id:
            name = con.execute("SELECT name FROM customers WHERE id=?", (body.customer_id,)).fetchone()["name"]
        hello = f"Здравствуйте, {name}! " if name else "Здравствуйте! "
        dr = f"Вам {prods[drink]['name'].lower()}? " if drink else ""
        tail = " Как раз скоро закончится срок годности, возьмёте со скидкой?" if top["expiring"] else ""
        script = f"{hello}{dr}К этому часто берут «{top['name']}», добавить к заказу?{tail}"
    return {"drink_id": drink, "daypart": daypart(hour), "recommendations": recs, "script": script}


class KioskReq(BaseModel):
    customer_id: int | None = None
    date: str | None = None   # для демо: подменить дату (YYYY-MM-DD)
    hour: int | None = None   # для демо: подменить час


@app.get("/api/kiosk/menu")
def kiosk_menu(date: str | None = None, hour: int | None = None, customer_id: int | None = None):
    """Меню киоска с учётом сезона, времени суток, акций и диетических ограничений гостя."""
    con = connect()
    ctx = ctxmod.make_context(date, hour)
    diet = _diet(con, customer_id)
    prods, have = _products(con), inventory.levels(con)
    items = []
    for p in prods.values():
        if not ctxmod.in_season(p["id"], ctx) or (p["category"] == "food" and p["stock"] <= 0):
            continue
        items.append({"id": p["id"], "name": p["name"], "category": p["category"], "stock": p["stock"],
                      "group": p["group"], "vol": p["vol"],
                      **ctxmod.price_info(p, ctx), "diet": dietmod.check(p, diet),
                      "out": _out_of_stock(have, prods, diet, p["id"])})
    return {"context": ctx, "diet": diet, "products": items, "groups": menumod.groups_payload()}


@app.post("/api/kiosk/suggest")
def kiosk_suggest(body: KioskReq):
    """Приветствие и персональные подсказки напитков для гостя (или популярные для нового)."""
    con = connect()
    ctx = ctxmod.make_context(body.date, body.hour)
    name = None
    hist: list[Order] = []
    if body.customer_id:
        name = con.execute("SELECT name FROM customers WHERE id=?", (body.customer_id,)).fetchone()["name"]
        hist = _history(con, body.customer_id)
    prods = _products(con)
    diet = _diet(con, body.customer_id)
    drinks, have = [], inventory.levels(con)
    for d in ctxmod.suggest_drinks(hist, ctx, prods, S.rec.p_drink, top_k=len(prods)):
        chk = dietmod.check(prods[d["product_id"]], diet)
        if chk["status"] == "blocked":
            continue   # то, что гостю нельзя, не предлагаем вообще
        if _out_of_stock(have, prods, diet, d["product_id"]):
            continue   # и то, что сейчас не из чего приготовить
        if chk["status"] == "swap":
            d["reason"] = f'{d["reason"]} · {chk["note"]}' if d["reason"] else chk["note"]
        drinks.append(d)
    return {"context": ctx, "greeting": ctxmod.greeting(name, ctx), "drinks": drinks[:3]}


def _clean_name(name: str) -> str:
    """Имя показывается на экранах кофейни: без разметки и не длиннее 40 знаков."""
    name = " ".join(name.split())
    if not name or len(name) > 40 or re.search(r'[<>&"`]', name):
        raise HTTPException(400, "Введите имя: до 40 букв, без специальных знаков")
    return name


def _digits(phone: str) -> str:
    d = re.sub(r"\D", "", phone or "")
    return "7" + d[1:] if len(d) == 11 and d.startswith("8") else d


def _create_customer(con, name: str, phone: str, diet: list[str], vec: np.ndarray) -> int:
    cur = con.execute(
        "INSERT INTO customers (name,phone,consent,bonus,prefs,diet,created_at) VALUES (?,?,1,?,?,?,?)",
        (name, phone, WELCOME_BONUS, "[]", json.dumps(dietmod.normalize(diet)), datetime.now().isoformat()),
    )
    con.execute("INSERT INTO embeddings VALUES (?,?)", (cur.lastrowid, vec.astype("float32").tobytes()))
    con.commit()
    S.index.rebuild(con)
    return cur.lastrowid


class Register(BaseModel):
    scan_id: str
    name: str
    phone: str
    consent: bool
    diet: list[str] = []   # необязательно: milk | gluten | nuts | eggs | vegan


@app.post("/api/register")
def register(body: Register):
    if not body.consent:
        raise HTTPException(400, "Без согласия на обработку биометрии регистрация невозможна")
    name = _clean_name(body.name)
    vec = S.scans.pop(body.scan_id, None)
    if vec is None:
        raise HTTPException(404, "Снимок не найден или устарел: распознайте гостя заново")
    con = connect()
    return customer_view(con, _create_customer(con, name, body.phone.strip(), body.diet, vec))


@app.post("/api/join")
async def join(name: str = Form(...), phone: str = Form(...), consent: bool = Form(False),
               diet: str = Form(""), image: UploadFile | None = File(None)):
    """Регистрация с телефона гостя: селфи -> вектор лица. Само фото не сохраняется."""
    if not consent:
        raise HTTPException(400, "Без согласия на обработку биометрии регистрация невозможна")
    name = _clean_name(name)
    digits = _digits(phone)
    if not 10 <= len(digits) <= 15:
        raise HTTPException(400, "Проверьте номер телефона")
    con = connect()
    # номер без SMS-подтверждения не привязываем к чужому профилю и его бонусам
    if any(_digits(r["phone"]) == digits for r in con.execute("SELECT phone FROM customers")):
        raise HTTPException(409, "Этот номер уже зарегистрирован. Подойдите к бариста")
    if isinstance(S.engine, SimulatedEngine):
        vec = S.engine.new_person()   # демо без распознавания: фото не читается
    else:
        if image is None:
            raise HTTPException(400, "Сделайте селфи")
        data = await image.read(MAX_PHOTO + 1)
        if len(data) > MAX_PHOTO:
            raise HTTPException(413, "Фото слишком большое")
        vec = S.engine.embed(data)
        if vec is None:
            raise HTTPException(422, "Лицо не найдено: снимите селфи при хорошем свете, телефон на вытянутой руке")
        if S.index.search(vec)[0] is not None:
            raise HTTPException(409, "Это лицо уже зарегистрировано: просто подойдите к планшету")
    _create_customer(con, name, "+" + digits, diet.split(","), vec)
    return {"name": name, "bonus": WELCOME_BONUS, "recognition": not isinstance(S.engine, SimulatedEngine)}


def _join_url(request: Request) -> str:
    if PUBLIC_URL:
        return PUBLIC_URL + "/join"
    proto = request.headers.get("x-forwarded-proto", request.url.scheme)
    return f"{proto}://{request.headers.get('host', request.url.netloc)}/join"


def _qr_png(text: str) -> bytes | None:
    try:
        import cv2
        code = cv2.QRCodeEncoder.create().encode(text)
    except (ImportError, AttributeError):
        return None
    img = np.pad(np.kron(code, np.ones((8, 8), dtype=np.uint8)), 32, constant_values=255)
    return cv2.imencode(".png", img)[1].tobytes()


@app.get("/api/join-link")
def join_link(request: Request):
    """Куда гостю идти с телефона. QR показываем, только если адрес открывается не с этого же компьютера."""
    url = _join_url(request)
    local = re.match(r"https?://(localhost|127\.|\[::1\])", url) is not None
    return {"url": url, "qr": not local and _qr_png(url) is not None}


@app.get("/api/join-qr.png")
def join_qr(request: Request):
    png = _qr_png(_join_url(request))
    if png is None:
        raise HTTPException(404, "QR недоступен: не установлен OpenCV")
    return Response(png, media_type="image/png")


class DietBody(BaseModel):
    diet: list[str]


@app.put("/api/customers/{cid}/diet")
def set_diet(cid: int, body: DietBody):
    """Гость меняет свои диетические ограничения (например, на экране профиля)."""
    con = connect()
    if not con.execute("SELECT 1 FROM customers WHERE id=?", (cid,)).fetchone():
        raise HTTPException(404, "Гость не найден")
    con.execute("UPDATE customers SET diet=? WHERE id=?", (json.dumps(dietmod.normalize(body.diet)), cid))
    con.commit()
    return customer_view(con, cid)


@app.delete("/api/customers/{cid}/biometrics")
def forget(cid: int):
    """Отзыв согласия: удаляем вектор лица, бонусный профиль остаётся."""
    con = connect()
    con.execute("DELETE FROM embeddings WHERE customer_id=?", (cid,))
    con.execute("UPDATE customers SET consent=0 WHERE id=?", (cid,))
    con.commit()
    S.index.rebuild(con)
    return {"ok": True}


class Item(BaseModel):
    product_id: int
    qty: int = 1


class ShownRec(BaseModel):
    product_id: int
    probability: float


class Checkout(BaseModel):
    customer_id: int | None = None
    items: list[Item]
    redeem: int = 0
    shown: list[ShownRec] = []
    source: str = "barista"      # kiosk | barista
    apply_promos: bool = False   # киоск: цены с акциями (серверный пересчёт, клиенту не доверяем)
    date: str | None = None
    hour: int | None = None


@app.post("/api/checkout")
def checkout(body: Checkout):
    if not body.items:
        raise HTTPException(400, "Пустой заказ")
    con = connect()
    prods = _products(con)
    if body.customer_id:   # последняя проверка на сервере: заказ с запрещённой гостю позицией не принимаем
        diet = _diet(con, body.customer_id)
        for it in body.items:
            chk = dietmod.check(prods[it.product_id], diet)
            if chk["status"] == "blocked":
                raise HTTPException(409, f"«{prods[it.product_id]['name']}» не подходит гостю: {', '.join(chk['conflicts'])}")
    wanted: dict[int, int] = defaultdict(int)
    for it in body.items:
        if it.product_id not in prods or it.qty < 1:
            raise HTTPException(400, "Неизвестная позиция или количество")
        wanted[it.product_id] += it.qty
    for pid, qty in wanted.items():
        if prods[pid]["category"] == "food" and prods[pid]["stock"] < qty:
            raise HTTPException(409, f"«{prods[pid]['name']}»: осталось {prods[pid]['stock']} шт.")
    need = inventory.requirements(list(wanted.items()), _plant_milk(prods, _diet(con, body.customer_id), wanted))
    lack = inventory.missing(inventory.levels(con), need)
    if lack:
        raise HTTPException(409, f"Не хватает на складе: {', '.join(lack)}")
    if body.apply_promos:
        ctx = ctxmod.make_context(body.date, body.hour)
        gross = sum(ctxmod.price_info(prods[i.product_id], ctx)["price"] * i.qty for i in body.items)
    else:
        gross = sum(prods[i.product_id]["price"] * i.qty for i in body.items)
    redeem = 0
    if body.customer_id and body.redeem > 0:
        bonus = con.execute("SELECT bonus FROM customers WHERE id=?", (body.customer_id,)).fetchone()["bonus"]
        redeem = min(body.redeem, bonus, gross)
    pay = gross - redeem
    earned = int(pay * CASHBACK) if body.customer_id else 0
    now = datetime.now().isoformat()
    cur = con.execute("INSERT INTO orders (customer_id,ts,total,status,source) VALUES (?,?,?,'new',?)",
                      (body.customer_id, now, gross, body.source))
    for it in body.items:
        con.execute("INSERT INTO order_items VALUES (?,?,?)", (cur.lastrowid, it.product_id, it.qty))
        con.execute("UPDATE products SET stock = MAX(stock-?,0) WHERE id=? AND category='food'", (it.qty, it.product_id))
    inventory.consume(con, need)
    bought = {i.product_id for i in body.items}
    for s in body.shown:
        con.execute("INSERT INTO rec_log (ts,customer_id,product_id,probability,accepted) VALUES (?,?,?,?,?)",
                    (now, body.customer_id, s.product_id, s.probability, int(s.product_id in bought)))
    if body.customer_id:
        con.execute("UPDATE customers SET bonus = bonus - ? + ? WHERE id=?", (redeem, earned, body.customer_id))
    con.commit()
    return {"order_id": cur.lastrowid, "ticket": _ticket(con, cur.lastrowid, now), "gross": gross, "redeemed": redeem, "to_pay": pay, "earned": earned,
            "customer": customer_view(con, body.customer_id) if body.customer_id else None}


# ---------- очередь заказов ----------
def _ticket(con, order_id: int, ts: str) -> int:
    """Номер заказа на сегодня (1, 2, 3...): его гость видит на табло."""
    return con.execute("SELECT COUNT(*) FROM orders WHERE substr(ts,1,10)=? AND id<=?", (ts[:10], order_id)).fetchone()[0]


def _active_orders(con) -> list[dict]:
    rows = con.execute(
        "SELECT o.id, o.ts, o.total, o.status, o.source, o.customer_id, c.name AS cname, c.prefs, c.diet "
        "FROM orders o LEFT JOIN customers c ON c.id=o.customer_id "
        "WHERE o.status IN ('new','preparing','ready') ORDER BY o.ts").fetchall()
    items = defaultdict(list)
    for r in con.execute("SELECT oi.order_id, p.name, oi.qty FROM order_items oi JOIN products p ON p.id=oi.product_id "
                         "WHERE oi.order_id IN (SELECT id FROM orders WHERE status IN ('new','preparing','ready'))"):
        items[r["order_id"]].append({"name": r["name"], "qty": r["qty"]})
    now = datetime.now()
    return [{"id": r["id"], "ticket": _ticket(con, r["id"], r["ts"]), "status": r["status"], "source": r["source"],
             "customer": r["cname"], "prefs": json.loads(r["prefs"]) if r["prefs"] else [],
             "diet": [dietmod.DIET_LABELS[t] for t in json.loads(r["diet"] or "[]") if t in dietmod.DIET_LABELS],
             "items": items[r["id"]],
             "total": r["total"], "ts": r["ts"],
             "waiting_min": round((now - datetime.fromisoformat(r["ts"])).total_seconds() / 60, 1)} for r in rows]


@app.get("/api/queue")
def queue():
    """Для экрана бариста: активные заказы с именем гостя и его предпочтениями."""
    return _active_orders(connect())


@app.get("/api/board")
def board():
    """Для публичного табло: только номера и статусы, без персональных данных."""
    orders = _active_orders(connect())
    return {"preparing": [o["ticket"] for o in orders if o["status"] in ("new", "preparing")],
            "ready": [o["ticket"] for o in orders if o["status"] == "ready"]}


class StatusBody(BaseModel):
    status: str


NEXT_STATUS = {"new": "preparing", "preparing": "ready", "ready": "done"}
STATUS_TS = {"preparing": "started_at", "ready": "ready_at", "done": "done_at"}


@app.post("/api/orders/{oid}/status")
def set_status(oid: int, body: StatusBody):
    con = connect()
    row = con.execute("SELECT status FROM orders WHERE id=?", (oid,)).fetchone()
    if not row:
        raise HTTPException(404, "Заказ не найден")
    if NEXT_STATUS.get(row["status"]) != body.status:
        raise HTTPException(409, f"Нельзя перевести заказ из «{row['status']}» в «{body.status}»")
    con.execute(f"UPDATE orders SET status=?, {STATUS_TS[body.status]}=? WHERE id=?",
                (body.status, datetime.now().isoformat(), oid))
    con.commit()
    return {"id": oid, "status": body.status}


# ---------- склад ----------
class StockChange(BaseModel):
    delta: float | None = Field(None, allow_inf_nan=False)   # приход (+) или списание (-)
    qty: float | None = Field(None, ge=0, allow_inf_nan=False)   # фактический остаток после пересчёта


def _new_qty(old: float, change: StockChange) -> float:
    if (change.delta is None) == (change.qty is None):
        raise HTTPException(400, "Укажите либо delta, либо qty")
    return change.qty if change.qty is not None else max(old + change.delta, 0)


@app.get("/api/stock")
def stock():
    """Остатки для кофейни: ингредиенты по разделам, выпечка и что сейчас нельзя приготовить."""
    con = connect()
    prods, have = _products(con), inventory.levels(con)
    pastry = [{"id": p["id"], "name": p["name"], "qty": p["stock"], "hours_left": p["hours_left"],
               "status": "out" if p["stock"] <= 0 else "low" if p["stock"] <= 2 else "ok"}
              for p in prods.values() if p["category"] == "food"]
    unavailable = [p["name"] for p in prods.values()
                   if p["category"] != "food" and _out_of_stock(have, prods, [], p["id"])]
    return {"groups": inventory.overview(con), "pastry": pastry, "unavailable": unavailable}


@app.post("/api/stock/pastry/{pid}")
def change_pastry(pid: int, body: StockChange):
    con = connect()
    row = con.execute("SELECT stock, hours_left FROM products WHERE id=? AND category='food'", (pid,)).fetchone()
    if not row:
        raise HTTPException(404, "Такой выпечки нет")
    new = int(_new_qty(row["stock"], body))
    shelf = {f[0]: f[3] for f in menumod.FOOD}.get(pid)
    # если витрина была пуста, это свежий привоз: срок годности считаем заново
    hours = shelf if row["stock"] <= 0 and new > 0 and shelf else row["hours_left"]
    con.execute("UPDATE products SET stock=?, hours_left=? WHERE id=?", (new, hours, pid))
    con.commit()
    return {"id": pid, "qty": new}


@app.post("/api/stock/{key}")
def change_stock(key: str, body: StockChange):
    con = connect()
    row = con.execute("SELECT qty FROM ingredients WHERE key=?", (key,)).fetchone()
    if not row:
        raise HTTPException(404, "Такой позиции на складе нет")
    new = round(_new_qty(row["qty"], body), 4)
    con.execute("UPDATE ingredients SET qty=? WHERE key=?", (new, key))
    con.commit()
    return {"key": key, "qty": new}


@app.get("/api/dashboard")
def dashboard(days: int = 7):
    """Сводка для управляющего за последние `days` дней (1 = сегодня)."""
    from .analytics import dashboard as build
    return build(connect(), days)


@app.get("/api/metrics")
def metrics():
    """Живая конверсия подсказок: доля принятых рекомендаций (для пилота)."""
    con = connect()
    r = con.execute("SELECT COUNT(*) n, COALESCE(SUM(accepted),0) a FROM rec_log").fetchone()
    return {"shown": r["n"], "accepted": r["a"], "acceptance_rate": (r["a"] / r["n"]) if r["n"] else None}


if FRONTEND.exists():
    app.mount("/static", StaticFiles(directory=FRONTEND), name="static")

    @app.get("/")
    @app.get("/kiosk")
    def kiosk():
        """Экран для гостя (планшет у стойки)."""
        return FileResponse(FRONTEND / "kiosk.html")

    @app.get("/barista")
    def barista():
        """Экран для персонала: карточка гостя и подсказки."""
        return FileResponse(FRONTEND / "index.html")

    @app.get("/staff")
    @app.get("/queue")
    def queue_page():
        """Экран кофейни: очередь заказов и наличие на складе."""
        return FileResponse(FRONTEND / "queue.html")

    @app.get("/join")
    def join_page():
        """Регистрация гостя с телефона."""
        return FileResponse(FRONTEND / "join.html")

    @app.get("/dashboard")
    def dashboard_page():
        """Дашборд управляющего."""
        return FileResponse(FRONTEND / "dashboard.html")

    @app.get("/collect")
    def collect_page():
        """Съёмка добровольцев для оценки FAR/FRR (только локально, SMARTPOS_COLLECT=1)."""
        if not collect.enabled():
            raise HTTPException(404, "Сбор снимков выключен")
        return FileResponse(FRONTEND / "collect.html")

    @app.get("/board")
    def board_page():
        """Табло выдачи заказов для гостей."""
        return FileResponse(FRONTEND / "board.html")
