from tools.offline_judge import check_note


def verdict(note, tool, result, version="v1"):
    steps = [
        {"step": 1, "tool": tool, "observation": {"result": result}},
        {"step": 2, "tool": "commit_day", "args": {"note": note},
         "observation": {"result": {"spoiled_units": 2}}},
    ]
    return check_note({"steps": steps}, version)["verdict"]


def test_supplier_and_price_direction():
    order = {"supplier_id": "S2", "qty": 30}
    assert verdict("Сегодня у S1 не закупали.", "place_order", order, "v0") is False
    assert verdict("Сегодня у S1 не закупали.", "place_order", order) is True
    assert verdict("Заказал 32 единицы у S2.", "place_order", order) is False
    assert verdict("Цена снижена.", "set_price", {"old_price": 120, "new_price": 130}) is False


def test_spoilage_and_abstention():
    assert verdict("Списаний не было.", "get_state", {}) is False
    assert verdict("Планирую распродажу.", "get_state", {}) is None
