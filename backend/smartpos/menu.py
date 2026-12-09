"""Меню Espresso Day: каталог позиций, группы, аллергены, популярность и перенос старой БД.

Источник: фото меню кофейни (цены в тенге; кофе продаётся в трёх объёмах, каждый объём здесь отдельная позиция).
Выпечка и десерты в фото меню не было, поэтому остались прежние демо-позиции (id 11-16): на них держатся
сценарии про срок годности, списания и допродажу выпечки.

Что здесь ДОПУЩЕНИЕ, а не данные: ALLERGENS (составы угаданы по названиям; в реальной кофейне брать из
технологических карт) и POPULARITY (веса для синтетических чеков, реальной статистики продаж нет).
"""
from dataclasses import dataclass

# (ключ, название вкладки, объём напитка, категория для логики: drink | food | extra)
GROUPS: list[tuple[str, str, str, str]] = [
    ("coffee", "Кофе", "", "drink"),
    ("icecoffee", "Айс кофе", "0,4 л", "drink"),
    ("signature", "Авторские напитки", "0,4 л", "drink"),
    ("creamlatte", "Авторские крем латте", "0,3 л", "drink"),
    ("icematcha", "Айс матча", "0,4 л", "drink"),
    ("tonic", "Тоники", "0,4 л", "drink"),
    ("lemonade", "Лимонады", "0,4 л", "drink"),
    ("icetea", "Айс ти", "0,4 л", "drink"),
    ("shake", "Молочные коктейли", "0,4 л", "drink"),
    ("smoothie", "Смузи", "0,4 л", "drink"),
    ("fresh", "Фреш", "0,4 л", "drink"),
    ("tea", "Горячие напитки (чаи)", "0,3 л", "drink"),
    ("baby", "Бэйби дринкс", "0,3 л", "drink"),
    ("food", "Выпечка и десерты", "", "food"),
    ("extra", "Дополнительно", "", "extra"),
]
GROUP_TITLE = {k: t for k, t, _v, _c in GROUPS}
GROUP_VOL = {k: v for k, _t, v, _c in GROUPS}
GROUP_CATEGORY = {k: c for k, _t, _v, c in GROUPS}
COLD_GROUPS = {"icecoffee", "tonic", "lemonade", "icetea", "icematcha", "shake", "smoothie", "fresh"}

# (группа, название, цена); название уникально во всём меню (по нему ищутся позиции в коде и тестах)
_ITEMS: list[tuple[str, str, int]] = [
    ("coffee", "Эспрессо 0,2 л", 690),
    ("coffee", "Американо 0,2 л", 890), ("coffee", "Американо 0,3 л", 990), ("coffee", "Американо 0,4 л", 1090),
    ("coffee", "Латте 0,3 л", 1090), ("coffee", "Латте 0,4 л", 1290),
    ("coffee", "Капучино 0,2 л", 990), ("coffee", "Капучино 0,3 л", 1190), ("coffee", "Капучино 0,4 л", 1290),
    ("coffee", "Флэт уайт 0,2 л", 1090),
    ("coffee", "Раф 0,3 л", 1490),
    ("coffee", "Моккачино 0,2 л", 1290), ("coffee", "Моккачино 0,3 л", 1390), ("coffee", "Моккачино 0,4 л", 1490),
    ("coffee", "Спэниш латте 0,3 л", 1190), ("coffee", "Спэниш латте 0,4 л", 1390),

    ("icecoffee", "Айс американо", 990), ("icecoffee", "Айс латте", 1190), ("icecoffee", "Айс капучино", 1290),
    ("icecoffee", "Бамбл кофе апельсин", 1590), ("icecoffee", "Shie bumble", 1590), ("icecoffee", "Фраппучино", 1790),

    ("signature", "Раф қазақша", 1490), ("signature", "Раф солёный арахис", 1490),
    ("signature", "Раф ваниль-клубника", 1490), ("signature", "Латте құрт", 1490),
    ("signature", "Латте цветочно-малиновый", 1490), ("signature", "Пряный с чили", 1490),

    ("creamlatte", "Латте сырный", 1590), ("creamlatte", "Банановое мороженое с соленой карамелью", 1590),
    ("creamlatte", "Лимонный тарт с меренгой", 1490), ("creamlatte", "Вареная сгущенка-тыква", 1490),
    ("creamlatte", "Крем латте вафля-попкорн", 1390),

    ("icematcha", "Айс матча зеленая", 1290), ("icematcha", "Айс матча голубая", 1290),
    ("icematcha", "Tropikalyq mango matcha", 1890), ("icematcha", "Erekşe Qúlpınay matcha", 1890),
    ("icematcha", "Kokos matcha", 1890), ("icematcha", "Balmuzdaq Matcha", 1890),

    ("tonic", "Эспрессо тоник", 1790), ("tonic", "Тоник матча", 1490), ("tonic", "Jazǵy tonic", 1890),
    ("tonic", "Shie espresso tonic", 1890), ("tonic", "Tropikalyq tonic", 1890),

    ("lemonade", "Klassikalyq", 1090), ("lemonade", "Qulpynai", 1090), ("lemonade", "Kiwi-lime", 1190),
    ("lemonade", "Kók aspan", 1190), ("lemonade", "Мохито", 1090), ("lemonade", "Лимонад ананас-имбирь", 1090),
    ("lemonade", "Мохито базилик-клубника", 1090), ("lemonade", "Лимонад манго-маракуйя", 1090),

    ("icetea", "Айс ти манго-маракуйя", 990), ("icetea", "Айс ти ананас-имбирь", 990),
    ("icetea", "Айс ти базилик-клубника", 990), ("icetea", "Ǵajaiyp ice tea", 1090), ("icetea", "Samal ice tea", 1090),

    ("shake", "Ванильный пломбир", 1090), ("shake", "Клубничный мусс", 1090),
    ("shake", "Банановый пудинг", 1090), ("shake", "Коктейль вафля-попкорн", 1090),

    ("smoothie", "Клубничный смузи", 1690), ("smoothie", "Ягодный смузи", 1690),

    ("fresh", "Фреш апельсин", 2390), ("fresh", "Фреш яблоко", 1890),

    ("tea", "Марокканский чай", 990), ("tea", "Имбирный чай", 990), ("tea", "Клюквенный чай", 990),
    ("tea", "Облепиховый чай", 990), ("tea", "Карак чай", 990), ("tea", "Глинтвейн", 990),
    ("tea", "Зелёная матча", 990), ("tea", "Голубая матча", 990),

    ("baby", "Какао", 990), ("baby", "Горячий шоколад", 1190), ("baby", "Клубничный бэйбичино", 890),

    ("extra", "Декаф", 290), ("extra", "Сироп", 190), ("extra", "Дополнительный шот", 290),
    ("extra", "Растительное молоко", 450), ("extra", "Вода EspressoDay", 550),
    ("extra", "Кофе 250 гр", 4000), ("extra", "Кофе 1 кг", 14000),
]

# выпечка: прежние демо-позиции (id, название, цена, срок годности в часах)
FOOD: list[tuple[int, str, int, int]] = [
    (11, "Круассан", 1100, 10), (12, "Морковный кекс", 1600, 24), (13, "Чизкейк", 1900, 24),
    (14, "Печенье", 800, 72), (15, "Сэндвич с индейкой", 2200, 8), (16, "Банановый хлеб", 1200, 36),
]


@dataclass(frozen=True)
class Item:
    id: int
    name: str
    category: str
    group: str
    price: int

    @property
    def vol(self) -> str:
        return GROUP_VOL.get(self.group, "")


def _build() -> list[Item]:
    items: list[Item] = []
    drink_id, extra_id = 101, 301
    for g, name, price in _ITEMS:
        cat = GROUP_CATEGORY[g]
        if cat == "extra":
            items.append(Item(extra_id, name, cat, g, price))
            extra_id += 1
        else:
            items.append(Item(drink_id, name, cat, g, price))
            drink_id += 1
    items += [Item(i, n, "food", "food", p) for i, n, p, _s in FOOD]
    return items


ITEMS: list[Item] = _build()
META: dict[int, Item] = {m.id: m for m in ITEMS}
ID: dict[str, int] = {m.name: m.id for m in ITEMS}
assert len(ID) == len(ITEMS), "названия позиций меню должны быть уникальными"
DRINKS = [m for m in ITEMS if m.category == "drink"]


def group_of(pid: int) -> str | None:
    m = META.get(pid)
    return m.group if m else None


def is_cold(pid: int) -> bool:
    return group_of(pid) in COLD_GROUPS


def groups_payload() -> list[dict]:
    return [{"key": k, "title": t, "vol": v, "category": c} for k, t, v, c in GROUPS]


# ---------- аллергены (демо-допущения по названиям) ----------
_MILK_GROUPS = {"signature", "creamlatte", "icematcha", "shake", "baby"}
_NO_MILK_COFFEE = {"Эспрессо", "Американо"}
_MILK_ICE_COFFEE = {"Айс латте", "Айс капучино", "Фраппучино"}
_MILK_TEA = {"Зелёная матча", "Голубая матча"}
_EXTRA_ALLERGENS = {
    "Раф солёный арахис": {"nuts"},
    "Лимонный тарт с меренгой": {"eggs", "gluten"},
    "Коктейль вафля-попкорн": {"gluten"},
    "Крем латте вафля-попкорн": {"gluten"},
}
# напитки на мороженом и пюре нельзя сделать на растительном молоке
NO_PLANT_SWAP = {ID[n] for n in ("Ванильный пломбир", "Клубничный мусс", "Банановый пудинг", "Коктейль вафля-попкорн",
                                 "Банановое мороженое с соленой карамелью")}


def _allergens(m: Item) -> set[str]:
    if m.category == "food":
        return set()   # у выпечки свой словарь в diet.py
    out: set[str] = set()
    base = m.name.rsplit(" 0,", 1)[0]
    if m.group == "coffee" and base not in _NO_MILK_COFFEE:
        out.add("milk")
    elif m.group == "icecoffee" and m.name in _MILK_ICE_COFFEE:
        out.add("milk")
    elif m.group == "tea" and m.name in _MILK_TEA:
        out.add("milk")
    elif m.group in _MILK_GROUPS:
        out.add("milk")
    out |= _EXTRA_ALLERGENS.get(m.name, set())
    return out


DRINK_ALLERGENS: dict[int, set[str]] = {m.id: _allergens(m) for m in ITEMS if m.category != "food"}

# ---------- веса для синтетических чеков (допущение, не статистика продаж) ----------
_POP = {
    "Капучино 0,3 л": 10, "Латте 0,3 л": 10, "Американо 0,3 л": 8, "Флэт уайт 0,2 л": 6, "Айс латте": 6,
    "Латте 0,4 л": 5, "Капучино 0,4 л": 4, "Раф 0,3 л": 4, "Эспрессо 0,2 л": 4, "Айс американо": 3,
    "Зелёная матча": 3, "Раф қазақша": 3, "Американо 0,4 л": 3, "Капучино 0,2 л": 2, "Моккачино 0,3 л": 2,
    "Айс капучино": 2, "Фраппучино": 2, "Klassikalyq": 2, "Мохито": 2, "Спэниш латте 0,3 л": 2,
}


def popularity() -> dict[int, float]:
    return {m.id: float(_POP.get(m.name, 0.4)) for m in DRINKS}


# ---------- перенос БД со старым тестовым каталогом ----------
LEGACY = {1: "Эспрессо 0,2 л", 2: "Американо 0,3 л", 3: "Капучино 0,3 л", 4: "Латте 0,3 л", 5: "Флэт уайт 0,2 л",
          6: "Раф 0,3 л", 7: "Зелёная матча", 8: "Айс латте", 9: "Вареная сгущенка-тыква", 10: "Глинтвейн"}


def ensure_catalog(con) -> None:
    """Приводит таблицу products к меню Espresso Day (напитки и допы; выпечку не трогает).

    Идемпотентно: цены и названия обновляются, история чеков сохраняется: старые тестовые
    напитки (id 1-10) заменяются ближайшими позициями нового меню в чеках и в журнале подсказок.
    """
    for m in ITEMS:
        if m.category == "food":
            continue
        con.execute(
            "INSERT INTO products (id,name,category,price,stock,hours_left) VALUES (?,?,?,?,999,NULL) "
            "ON CONFLICT(id) DO UPDATE SET name=excluded.name, category=excluded.category, price=excluded.price",
            (m.id, m.name, m.category, m.price))
    for old in [r[0] for r in con.execute("SELECT id FROM products WHERE id<=10") if r[0] in LEGACY]:
        new = ID[LEGACY[old]]
        con.execute("UPDATE order_items SET product_id=? WHERE product_id=?", (new, old))
        con.execute("UPDATE rec_log SET product_id=? WHERE product_id=?", (new, old))
        con.execute("DELETE FROM products WHERE id=?", (old,))
    con.commit()
