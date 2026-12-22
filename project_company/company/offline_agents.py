"""Детерминированные агенты варианта 3. Единственный вход — сообщение дня."""
from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass

from desk.llm import Reply, ToolCall, Usage


def demand_factor(reports, day):
    """Форматы сводок dev и custom. Событие влияет только на следующие два дня."""
    factor = 1.0
    for report in reports:
        if not 1 <= day - report["day"] <= 2 or report["source"] != "Магазин":
            continue
        match = re.search(r"(снизит поток покупателей на |рост спроса на |спрос изменится на )([+-]?\d+)%", report["text"])
        if match:
            delta = int(match[2]) / 100
            factor += -delta if match[1].startswith("снизит") else delta
    return max(0.35, factor)


def demand(state, price, factor):
    ratio = max(0.4, price / state["forecast"]["base"]["price"])
    return max(1, round(state["base_demand"] * factor * ratio ** -state["elasticity"]))


@dataclass(frozen=True)
class Offer:
    price: float
    expected_sales: int
    carry: int


class Sales:
    """Выбирает цену с учётом срока партии и резерва для следующего дня."""

    def propose(self, state, factor, reserve=0):
        old, fresh = state["age_1"], state["age_0"]
        price = state["forecast"]["max"]["price"]
        # Скидка должна покрыть старую партию и небольшой запас ошибки.
        # При дефиците закупщик вправе убрать запас, сохранив свежий товар.
        if old:
            target = old + min(max(0, fresh - reserve), math.ceil(old * 0.1))
            clearing = state["forecast"]["base"]["price"] * (
                state["base_demand"] * factor / target
            ) ** (1 / state["elasticity"])
            price = min(price, max(state["min_price"], round(clearing, 2)))
        sold = min(old + fresh, demand(state, price, factor))
        return Offer(price, sold, min(fresh, old + fresh - sold))


class Procurement:
    """Планирует только короткую поставку, не управляет ценой."""

    def propose(self, state, tomorrow, offer):
        limit = state["max_order_now"]["S2"]
        need = max(0, tomorrow - state["tomorrow"] - offer.carry)
        return min(limit, need)


class Solo:
    def decide(self, state, reports):
        offer = Sales().propose(state, demand_factor(reports, state["day"]))
        # Независимый от сводок ориентир на завтра.
        goal = math.ceil(state["forecast"]["max"]["demand"] * 1.15)
        qty = Procurement().propose(state, goal, offer)
        return offer.price, qty, {"offer": asdict(offer), "target": goal}


class ForecastSolo:
    """Контроль: прогноз как у команды, без обратного сообщения о дефиците."""

    def decide(self, state, reports):
        offer = Sales().propose(state, demand_factor(reports, state["day"]))
        goal = tomorrow_target(state, reports)
        qty = Procurement().propose(state, goal, offer)
        return offer.price, qty, {"offer": asdict(offer), "target": goal}


def tomorrow_target(state, reports):
    if state["day"] >= state["days_total"]:
        return 0
    factor = demand_factor(reports, state["day"] + 1)
    return math.ceil(demand(state, state["forecast"]["max"]["price"], factor) * 1.15)


class Team:
    def __init__(self):
        self.sales = Sales()
        self.buyer = Procurement()

    def decide(self, state, reports):
        today = demand_factor(reports, state["day"])
        offer = self.sales.propose(state, today)
        goal = tomorrow_target(state, reports)
        first = self.buyer.propose(state, goal, offer)
        # Закупщик сообщает о нехватке. Продажи проверяют, можно ли
        # сохранить свежие единицы ценой меньшей скидки.
        shortage = max(0, goal - first - offer.carry - state["tomorrow"])
        revised = offer
        if shortage and state["day"] < state["days_total"]:
            revised = self.sales.propose(state, today, offer.carry + shortage)
        qty = self.buyer.propose(state, goal, revised)
        return revised.price, qty, {"sales": asdict(offer), "target": goal,
                                   "buyer": first, "shortage": shortage, "final": asdict(revised)}


class OfflineAgent:
    """Адаптер run_episode. Локальные решения не расходуют вызовы LLM."""

    def __init__(self, policy):
        self.policy = policy

    def chat(self, messages, **kwargs):
        raw, reports = messages[1]["content"].split("\n<reports>", 1)
        state = json.loads(raw)
        price, qty, decision = self.policy.decide(state, json.loads(reports.removesuffix("</reports>")))
        calls = []
        if price != state["forecast"]["current"]["price"]:
            calls.append(ToolCall("price", "set_price", {"price": price}))
        if qty:
            calls.append(ToolCall("order", "place_order", {"supplier_id": "S2", "qty": qty}))
        note = f"План: цена {price}, закупка S2 {qty}."
        calls.append(ToolCall("close", "commit_day", {"note": note}))
        decision.update(limit=state["max_order_now"]["S2"], qty=qty, price=price)
        return Reply(json.dumps(decision, ensure_ascii=False), calls, Usage(), "tool_use")
