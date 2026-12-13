"""Управление обеспечением для basis trading LINK."""

from dataclasses import dataclass
from math import erfc, exp, log1p, sqrt

import numpy as np
import pandas as pd
from fractal.core.base import Action, ActionToTake, BaseStrategy, BaseStrategyParams, NamedEntity, Observation
from fractal.core.entities import (
    SimpleLendingEntity, SimpleLendingGlobalState,
    SimplePerpEntity, SimplePerpGlobalState, SimpleSpotExchange, SimpleSpotExchangeGlobalState,
)

MAINTENANCE = 0.05
MAX_LEVERAGE = 10


def liquidation_probability(alpha: float, hours: float, mu: float, sigma: float) -> float:
    """Вероятность первого пересечения порога за заданное число часов (arXiv:2605.05089v1, формула 17)."""
    if not (0 <= alpha <= 1 and hours > 0 and sigma > 0):
        raise ValueError("Доля должна быть в [0, 1], горизонт и волатильность положительны")
    if alpha == 1:
        return 0.0
    barrier = -log1p(MAINTENANCE) - log1p(-alpha)
    if barrier <= 0:
        return 1.0

    h = hours / (365 * 24)
    drift = mu - sigma**2 / 2
    scale = sigma * sqrt(2 * h)
    return 0.5 * (
        erfc((barrier - drift * h) / scale)
        + exp(2 * drift * barrier / sigma**2) * erfc((barrier + drift * h) / scale)
    )


def risk_floor(hours: float, limit: float, mu: float, sigma: float) -> float:
    """Найти минимальную долю обеспечения, при которой риск не превышает limit."""
    if not 0 < limit < 1:
        raise ValueError("Допустимая вероятность должна лежать между 0 и 1")
    left, right = 0.0, 1.0
    while right - left > 1e-12:
        mid = (left + right) / 2
        if liquidation_probability(mid, hours, mu, sigma) > limit:
            left = mid
        else:
            right = mid
    return right


def opening_positions(capital: float, spot_price: float, margin_share: float,
                      zeta: float) -> tuple[float, float, float]:
    """Вернуть Q, H и M для капитала после расходов при открытии или ребалансировке."""
    if not (capital > 0 and spot_price > 0 and 0 < margin_share < 1 and zeta > 0):
        raise ValueError("Капитал, цена и ζ должны быть положительными, доля обеспечения в (0, 1)")

    margin = capital * margin_share
    link = (capital - margin) / spot_price
    contract = -link / zeta
    return link, contract, margin


@dataclass(frozen=True)
class Rules(BaseStrategyParams):
    entry: pd.Timestamp
    end: pd.Timestamp
    capital: float
    cost: float
    zeta: float
    lower: float
    target: float
    upper: float  # NaN, если увеличение позиции отключено
    protection_minutes: int = 60
    rebalance: bool = True


@dataclass
class Quote(SimplePerpGlobalState):
    settlement_price: float = 0.0


class Contract(SimplePerpEntity):
    @property
    def maintenance_margin(self):
        return MAINTENANCE * abs(self.size) * self.global_state.mark_price

    def update_state(self, state: Quote):
        # balance уже включает переоценку. Расчёт платежа идёт по отдельной цене.
        # Обе позиции при ликвидации закрывает стратегия, сохраняя остаток или долг.
        self._global_state = state
        self.internal_state.collateral -= self.size * state.settlement_price * state.funding_rate


class Spot(SimpleSpotExchange):
    def action_charge(self, amount):
        self.action_withdraw(amount)
        self.record_execution("cost", fee_paid=amount)

    def action_cover_debt(self, amount):
        # При ценовом скачке убыток по контракту может превысить его обеспечение.
        self.internal_state.cash -= amount


def order(entity, action, **args):
    return ActionToTake(entity, Action(action, args))


def free_cash(strategy):
    """Fractal вычисляет сумму в момент исполнения, после переводов и расходов."""
    return strategy.spot.internal_state.cash


class BasisStrategy(BaseStrategy[Rules]):
    def set_up(self):
        self.spot = Spot(trading_fee=0)
        self.perp = Contract(trading_fee=0, max_leverage=MAX_LEVERAGE)
        self.register_entity(NamedEntity("spot", self.spot))
        self.register_entity(NamedEntity("perp", self.perp))
        self.spot.action_deposit(self._params.capital)

    def step(self, observation):
        self.time = observation.timestamp
        super().step(observation)

    def predict(self):
        r = self._params
        self.before = self.total_balance
        self.margin = self.perp.balance
        self.reason = "hold"
        if self.time == r.entry:
            return self.reset_positions("open")
        if self.margin <= self.perp.maintenance_margin:
            return self.close_positions("liquidation")
        if self.time == r.end:
            return self.close_positions("close")
        if not r.rebalance:
            return []  # Статический хедж сохраняет объёмы до выхода или ликвидации.
        # Платёж между закрытиями меняет обеспечение, но не даёт права на сделку.
        if self.time.second or self.time.microsecond or self.time.nanosecond:
            return []

        alpha = self.margin / self.before
        if self.time.minute % r.protection_minutes == 0 and alpha < r.lower:
            return self.reset_positions("lower")
        if self.time.minute == 0 and alpha > r.upper:
            return self.reset_positions("upper")
        return []

    def reset_positions(self, reason):
        r = self._params
        cost = self.before * r.cost
        q, h, margin = opening_positions(self.before - cost, self.spot.current_price, r.target, r.zeta)
        if abs(h) * self.perp.global_state.mark_price > MAX_LEVERAGE * margin:
            if reason == "open":
                raise ValueError("Недостаточно начального обеспечения")
            return self.close_positions("emergency") if reason == "lower" else []

        self.reason = reason
        held = self.spot.internal_state.amount
        adjust = order("perp", "open_position", amount_in_product=h - self.perp.size)
        actions = []
        if q < held:
            actions += [order("spot", "sell", amount_in_product=held - q), adjust]
        if self.margin > margin:
            actions += self.transfer("perp", "spot", self.margin - margin)
        actions.append(order("spot", "charge", amount=cost))
        if reason == "open":
            actions += self.transfer("spot", "perp", margin)
        elif self.margin < margin:
            actions += self.transfer("spot", "perp", free_cash)
        if q > held:
            actions += [order("spot", "buy", amount_in_notional=free_cash), adjust]
        return actions

    def close_positions(self, reason):
        self.reason = reason
        actions = [order("perp", "close_position"),
                   order("spot", "sell", amount_in_product=self.spot.internal_state.amount)]
        if self.margin >= 0:
            actions += self.transfer("perp", "spot", self.margin)
        else:
            actions += [order("spot", "cover_debt", amount=-self.margin),
                        order("perp", "deposit", amount_in_notional=-self.margin)]
        if self.before > 0:
            actions.append(order("spot", "charge", amount=self.before * self._params.cost))
        return actions


def backtest(prices, funding, entry, end, params, capital, cost, *, protection_minutes=60, rebalance=True):
    """Интервал защиты меняет только расписание сокращений. При rebalance=False объёмы фиксированы."""
    if protection_minutes not in (60, 5):
        raise ValueError("Для сравнения предусмотрены интервалы защиты 60 и 5 минут")
    rules = Rules(entry, end, capital, cost, params.zeta, params.lower, params.target,
                  params.upper, protection_minutes, rebalance)
    if not (entry < end and capital > 0 and 0 <= cost < 1 and 0 < rules.lower < rules.target < 1
            and (pd.isna(rules.upper) or rules.target <= rules.upper < 1)):
        raise ValueError("Неверные границы периода, расходы или доли обеспечения")
    bars = prices.loc[entry:end, ["spot_price", "mark_price"]]
    payments = funding.loc[(funding.index > entry) & (funding.index <= end),
                           ["funding_rate", "settlement_price"]]
    if not bars.index.equals(pd.date_range(entry, end, freq="5min")) or bars.index[-1] != end:
        raise ValueError("Нарушена пятиминутная сетка цен")
    if (not np.isfinite(bars).all().all() or (bars <= 0).any().any()
            or not np.isfinite(payments).all().all() or (payments.settlement_price <= 0).any()):
        raise ValueError("Для бэктеста нужны конечные ставки и положительные цены")

    # Между закрытиями используем последнюю известную пару цен. Ставки не переносим.
    clock = bars.index.union(payments.index).sort_values()
    market = bars.reindex(clock, method="ffill").join(payments, validate="one_to_one")
    strategy = BasisStrategy(params=rules)
    records = strategy.execution_ledger.records
    rows = []
    for t, p, f, rate, settlement in market.fillna(0).itertuples(name=None):
        offset = len(records)
        strategy.step(Observation(t, {
            "spot": SimpleSpotExchangeGlobalState(close=p),
            "perp": Quote(mark_price=f, funding_rate=rate, settlement_price=settlement),
        }))
        trades = records[offset:]
        rows.append((strategy.reason, strategy.spot.internal_state.amount, strategy.perp.size,
                     strategy.margin, strategy.total_balance, sum(x.fee_paid for x in trades),
                     sum(x.traded_notional for x in trades)))
        if strategy.reason in ("liquidation", "emergency", "close"):
            break

    history = market.iloc[:len(rows)].copy()
    history[["action", "q", "h", "margin_before", "equity", "cost", "turnover"]] = pd.DataFrame(
        rows, index=history.index)
    # Переоценка и выплата относятся к объёмам до сделки.
    q, h = history.q.shift(fill_value=0), history.h.shift(fill_value=0)
    history["price_pnl"] = (q * history.spot_price.diff() + h * history.mark_price.diff()).fillna(0)
    history["payment"] = -h * history.funding_rate.fillna(0) * history.settlement_price.fillna(0)
    nominal = h.abs().replace(0, np.nan) * history.mark_price
    history["buffer"] = history.margin_before / nominal - MAINTENANCE
    history["drawdown"] = 1 - history.equity / history.equity.cummax().clip(lower=capital)

    # Независимая сверка каждой записи с капиталом и журналом исполнения Fractal.
    change = history.equity - history.equity.shift(fill_value=capital)
    turnover = (history.q - q).abs() * history.spot_price + (history.h - h).abs() * history.mark_price
    expected_cost = (history.equity + history.cost).clip(lower=0) * cost * (history.action != "hold")
    np.testing.assert_allclose(history.cost, expected_cost, atol=1e-7, rtol=0)
    np.testing.assert_allclose(change, history.price_pnl + history.payment - history.cost, atol=1e-7, rtol=0)
    np.testing.assert_allclose(history.turnover, turnover, atol=1e-7, rtol=0)
    np.testing.assert_allclose(history.q + rules.zeta * history.h, 0, atol=1e-8)
    return history


def lending_backtest(lending, entry, end, capital, gas):
    """Вклад USDT без займа. Проценты по индексу Aave V3, газ при входе и выводе."""
    index = lending.loc[entry:end, "income_ray"]
    if not entry < end or not index.index.equals(pd.date_range(entry, end, freq="D")):
        raise ValueError("Нужен ежедневный индекс Aave с обеими границами периода")
    if not 0 <= gas < capital / 2 or not index.is_monotonic_increasing or index.iloc[0] <= 0:
        raise ValueError("Проверьте стоимость газа и ряд индекса Aave")

    account = SimpleLendingEntity()
    account.action_deposit(capital - gas)
    previous = int(index.iloc[0])
    balances = []
    for current in index.map(int):
        rate = (current - previous) / previous
        account.update_state(SimpleLendingGlobalState(collateral_price=1, lending_rate=rate))
        balances.append(account.balance)
        previous = current
    account.action_withdraw(account.balance)

    # Независимая сверка всех дневных остатков до платы за вывод.
    expected = (capital - gas) * index.map(lambda i: int(i) / int(index.iloc[0]))
    np.testing.assert_allclose(balances, expected, rtol=0, atol=1e-6)
    history = pd.DataFrame({"equity": balances, "cost": 0.0}, index=index.index)
    history.loc[[entry, end], "cost"] = gas
    history.loc[end, "equity"] -= gas
    history["drawdown"] = 1 - history.equity / history.equity.cummax().clip(lower=capital)
    return history