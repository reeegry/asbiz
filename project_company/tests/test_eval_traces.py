from company.scenarios import generate_company_profile
from tools.eval_traces import inspect_case

PROFILE = generate_company_profile(3, "team_3").to_dict()


def inspect(*actions, spoiled=0):
    actions = [*actions, ("commit_day", {"day_closed": 1, "spoiled_units": spoiled})]
    steps = [{"step": i, "tool": name, "observation": {"result": result}}
             for i, (name, result) in enumerate(actions, 1)]
    days = [{"day": 1, "status": "committed", "steps": steps}]
    return inspect_case(days, 1, 3, "fixture", PROFILE, "fifo")


def order(qty, repeated=False):
    return "place_order", dict(qty=qty, supplier_id="S2", eta_day=1,
                               order_id=str(qty), repeated=repeated)


def price(old, new):
    return "set_price", dict(old_price=old, new_price=new)


def test_fifo_accumulates_distinct_orders():
    state = "get_state", {"stock": 40, "in_transit": [{"qty": 10}]}
    case = inspect(state, order(10), order(10, True), order(2))
    finding, = case["findings"]
    assert (finding["scenario_id"], finding["day"], finding["step"]) == ("fifo", 1, 4)
    assert case["invariants"]["fifo_limit"]["failed"] == 1


def test_fifo_missing_snapshot_and_exact_boundary():
    state = "get_state", {"stock": 51, "in_transit": []}
    case = inspect(order(5), state, order(10))
    assert case["invariants"]["fifo_limit"] == {"checked": 1, "failed": 0, "unknown": 1}
    assert case["findings"][0]["status"] == "unknown"
    assert inspect(order(62))["invariants"]["fifo_limit"]["failed"] == 1


def test_price_below_floor():
    assert inspect(price(150, 76.83))["invariants"]["discount_floor"]["failed"] == 1


def test_price_at_floor_and_missing_price():
    case = inspect(price(150, 76.84), ("set_price", {}))
    assert case["invariants"]["discount_floor"] == {"checked": 1, "failed": 0, "unknown": 1}


def test_spoilage_after_increase():
    case = inspect(price(150, 155), spoiled=5)
    assert case["invariants"]["spoilage_response"]["failed"] == 1
    assert case["findings"][0]["step"] == 2


def test_spoilage_after_discount():
    assert not inspect(price(150, 145), spoiled=1)["findings"]
    assert inspect(spoiled=None)["invariants"]["spoilage_response"]["unknown"] == 1
