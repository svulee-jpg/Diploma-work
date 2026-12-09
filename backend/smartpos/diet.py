"""Диетические ограничения гостя: фильтр меню и подсказок.

Идея взята у открытого киоска Kiosk_KNU (исключение блюд с аллергенами из рекомендаций);
реализация своя. Пометки аллергенов в ALLERGENS ниже: демонстрационные допущения по типовым
рецептурам. В реальной кофейне их нужно заменить данными из технологических карт.
"""

from .menu import DRINK_ALLERGENS, NO_PLANT_SWAP

DIET_LABELS = {
    "milk": "молоко и лактоза",
    "gluten": "глютен",
    "nuts": "орехи",
    "eggs": "яйца",
    "vegan": "веганское питание",
}

# вегану недоступны и молочные продукты, и яйца
VEGAN_EXCLUDES = {"milk", "eggs"}

# product_id -> аллергены в позиции (демо-допущения, см. докстринг модуля).
# Напитки и допы: menu.DRINK_ALLERGENS (по названиям позиций меню), выпечка: ниже.
ALLERGENS: dict[int, set[str]] = {
    **DRINK_ALLERGENS,
    11: {"gluten", "milk", "eggs"},                        # круассан
    12: {"gluten", "eggs", "nuts"},                        # морковный кекс
    13: {"gluten", "milk", "eggs"},                        # чизкейк
    14: {"gluten", "milk", "eggs"},                        # печенье
    15: {"gluten", "eggs"},                                # сэндвич с индейкой
    16: {"gluten", "eggs", "nuts"},                        # банановый хлеб
}

# напиток, в котором единственный аллерген молоко, можно приготовить на растительном молоке
PLANT_MILK_NOTE = "Можно на овсяном молоке"


def normalize(diet) -> list[str]:
    """Оставляет только известные теги, без повторов, в порядке DIET_LABELS."""
    given = set(diet or [])
    return [t for t in DIET_LABELS if t in given]


def excluded_allergens(diet) -> set[str]:
    out = set(normalize(diet))
    if "vegan" in out:
        out |= VEGAN_EXCLUDES
    out.discard("vegan")
    return out


def check(product: dict, diet) -> dict:
    """Статус позиции для гостя: ok | swap (напиток можно сделать без молока) | blocked.

    conflicts: названия аллергенов, из-за которых позиция не подходит.
    """
    bad = excluded_allergens(diet) & ALLERGENS.get(product["id"], set())
    if not bad:
        return {"status": "ok", "conflicts": [], "note": None}
    names = [DIET_LABELS[t] for t in DIET_LABELS if t in bad]
    if bad == {"milk"} and product["category"] == "drink" and product["id"] not in NO_PLANT_SWAP:
        return {"status": "swap", "conflicts": names, "note": PLANT_MILK_NOTE}
    return {"status": "blocked", "conflicts": names, "note": None}
