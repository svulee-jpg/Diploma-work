"""Склад кофейни: ингредиенты и расходники, расход на порцию, наличие позиций меню.

ДОПУЩЕНИЕ, а не данные: нормы расхода (recipe) и стартовые остатки придуманы для демо по названиям
напитков. В реальной кофейне их нужно взять из технологических карт и инвентаризации.
Выпечка здесь не хранится: у неё свой остаток в таблице products (штуки и срок годности).
"""
from . import menu

# (ключ, название, раздел, единица, стартовый остаток, порог «заканчивается», шаг прихода)
INGREDIENTS: list[tuple[str, str, str, str, float, float, float]] = [
    ("milk", "Молоко 3,2%", "Молоко и сливки", "л", 30, 8, 10),
    ("oat_milk", "Растительное молоко (овсяное)", "Молоко и сливки", "л", 6, 2, 3),
    ("cream", "Сливки", "Молоко и сливки", "л", 6, 2, 3),
    ("condensed", "Сгущённое молоко", "Молоко и сливки", "кг", 3, 1, 1),
    ("ice_cream", "Мороженое пломбир", "Молоко и сливки", "кг", 5, 1.5, 2),
    ("beans", "Кофе в зёрнах", "Кофе и чай", "кг", 8, 2, 1),
    ("decaf", "Кофе без кофеина", "Кофе и чай", "кг", 1, 0.3, 0.5),
    ("tea", "Чайный лист и сборы", "Кофе и чай", "кг", 1.5, 0.3, 0.5),
    ("matcha", "Матча зелёная (порошок)", "Порошки", "кг", 0.5, 0.2, 0.2),
    ("blue_matcha", "Матча голубая (порошок)", "Порошки", "кг", 0.09, 0.1, 0.1),
    ("cocoa", "Какао и шоколад", "Порошки", "кг", 2, 0.5, 0.5),
    ("syrup", "Сиропы", "Сиропы и добавки", "л", 6, 1.5, 1),
    ("caramel", "Солёная карамель", "Сиропы и добавки", "л", 2, 0.5, 1),
    ("puree", "Фруктовые и ягодные пюре", "Сиропы и добавки", "л", 5, 1.5, 1),
    ("tonic", "Тоник", "Напитки и фрукты", "л", 12, 3, 6),
    ("oranges", "Апельсины", "Напитки и фрукты", "кг", 8, 2, 5),
    ("apples", "Яблоки", "Напитки и фрукты", "кг", 5, 1.5, 3),
    ("berries", "Ягоды замороженные", "Напитки и фрукты", "кг", 3, 1, 1),
    ("water", "Вода EspressoDay (бутылки)", "Напитки и фрукты", "шт", 48, 12, 24),
    ("cups", "Стаканы с крышками", "Расходники и упаковка", "шт", 600, 150, 200),
    ("straws", "Трубочки", "Расходники и упаковка", "шт", 400, 100, 200),
    ("pack250", "Кофе 250 гр (пачки на продажу)", "Расходники и упаковка", "шт", 10, 3, 5),
    ("pack1000", "Кофе 1 кг (пачки на продажу)", "Расходники и упаковка", "шт", 5, 2, 3),
]
NAMES = {k: n for k, n, *_ in INGREDIENTS}
_DAIRY = ("milk", "cream", "condensed")   # что заменяется растительным молоком для гостя без лактозы


def recipe(pid: int) -> dict[str, float]:
    """Расход на одну порцию (демо-нормы). Пустой словарь: позиция склад не расходует (выпечка)."""
    m = menu.META.get(pid)
    if m is None or m.category == "food":
        return {}
    name, g = m.name.lower(), m.group
    if g == "extra":
        if name == "декаф":
            return {"decaf": 0.009}
        if name == "сироп":
            return {"syrup": 0.02}
        if name == "дополнительный шот":
            return {"beans": 0.009}
        if name == "растительное молоко":
            return {"oat_milk": 0.2}
        if name.startswith("вода"):
            return {"water": 1}
        return {"pack1000": 1} if "1 кг" in name else {"pack250": 1}

    out: dict[str, float] = {"cups": 1}
    if menu.is_cold(pid):
        out["straws"] = 1

    def use(key: str, amount: float) -> None:
        out[key] = round(out.get(key, 0) + amount, 4)

    if g == "coffee":
        vol = float(name.rsplit(" ", 2)[-2].replace(",", "."))
        base = name.rsplit(" 0,", 1)[0]
        use("beans", 0.018 if vol >= 0.4 else 0.009 if vol <= 0.2 else 0.012)
        if base == "раф":
            use("cream", 0.2)
            use("syrup", 0.02)
        elif base not in ("эспрессо", "американо"):
            use("milk", round(vol * 0.8, 3))
        if base == "моккачино":
            use("cocoa", 0.01)
        if base == "спэниш латте":
            use("condensed", 0.03)
    elif g == "icecoffee":
        use("beans", 0.018)
        if name in ("айс латте", "айс капучино", "фраппучино"):
            use("milk", 0.2)
        if name == "фраппучино":
            use("cream", 0.03)
            use("syrup", 0.02)
        if "апельсин" in name:
            use("oranges", 0.25)
        if name == "shie bumble":
            use("puree", 0.06)
    elif g in ("signature", "creamlatte"):
        use("beans", 0.018)
        use("milk", 0.22)
        use("syrup", 0.02)
        if name.startswith("раф") or g == "creamlatte":
            use("cream", 0.07)
        if "карамел" in name:
            use("caramel", 0.025)
        if "сгущ" in name:
            use("condensed", 0.03)
    elif g == "icematcha":
        use("blue_matcha" if "голуб" in name else "matcha", 0.004)
        use("milk", 0.25)
        if "mango" in name or "qúlpın" in name:
            use("puree", 0.05)
        if "balmuzdaq" in name:
            use("ice_cream", 0.06)
    elif g == "tonic":
        use("tonic", 0.2)
        if "espresso" in name or "эспрессо" in name:
            use("beans", 0.018)
        elif "матча" in name:
            use("matcha", 0.004)
        if name not in ("эспрессо тоник", "тоник матча"):
            use("puree", 0.04)
    elif g == "lemonade":
        use("puree", 0.06)
    elif g == "icetea":
        use("tea", 0.004)
        use("puree", 0.04)
    elif g == "shake":
        use("milk", 0.2)
        use("ice_cream", 0.12)
        use("syrup", 0.02)
    elif g == "smoothie":
        use("berries", 0.15)
        use("puree", 0.05)
    elif g == "fresh":
        use("oranges", 0.8) if "апельсин" in name else use("apples", 0.7)
    elif g == "tea":
        if "матча" in name:
            use("blue_matcha" if "голуб" in name else "matcha", 0.004)
            use("milk", 0.25)
        else:
            use("tea", 0.005)
            if name == "карак чай":
                use("milk", 0.1)
            if name == "глинтвейн":
                use("puree", 0.05)
    elif g == "baby":
        use("milk", 0.25)
        use("puree", 0.03) if "клубнич" in name else use("cocoa", 0.02)
    return out


def requirements(items: list[tuple[int, int]], plant_milk: set[int] = frozenset()) -> dict[str, float]:
    """Суммарный расход на заказ [(product_id, qty)]; plant_milk: позиции, которые делаются на растительном молоке."""
    total: dict[str, float] = {}
    for pid, qty in items:
        for key, amount in recipe(pid).items():
            if pid in plant_milk and key in _DAIRY:
                key = "oat_milk"
            total[key] = total.get(key, 0) + amount * qty
    return total


def ensure(con) -> None:
    """Добавляет недостающие ингредиенты в БД; уже введённые остатки не трогает."""
    con.executemany("INSERT OR IGNORE INTO ingredients (key, qty, low_at) VALUES (?,?,?)",
                    [(k, start, low) for k, _n, _g, _u, start, low, _s in INGREDIENTS])
    con.commit()


def levels(con) -> dict[str, float]:
    return {r["key"]: r["qty"] for r in con.execute("SELECT key, qty FROM ingredients")}


def missing(have: dict[str, float], need: dict[str, float]) -> list[str]:
    """Названия того, чего не хватает."""
    return [NAMES[k] for k, v in need.items() if have.get(k, 0) + 1e-9 < v]


def consume(con, need: dict[str, float]) -> None:
    for key, amount in need.items():
        con.execute("UPDATE ingredients SET qty = ROUND(MAX(qty-?, 0), 4) WHERE key=?", (amount, key))


def status(qty: float, low_at: float) -> str:
    return "out" if qty <= 1e-9 else "low" if qty <= low_at else "ok"


def overview(con) -> list[dict]:
    """Склад по разделам для экрана кофейни."""
    rows = {r["key"]: r for r in con.execute("SELECT * FROM ingredients")}
    groups: dict[str, list[dict]] = {}
    for key, name, group, unit, _start, _low, step in INGREDIENTS:
        r = rows[key]
        groups.setdefault(group, []).append({"key": key, "name": name, "unit": unit, "qty": round(r["qty"], 3),
                                             "low_at": r["low_at"], "step": step, "status": status(r["qty"], r["low_at"])})
    return [{"title": t, "items": v} for t, v in groups.items()]
