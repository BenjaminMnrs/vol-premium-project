from AlgorithmImports import *
from collections import namedtuple
from datetime import timedelta
from math import erf, exp, floor, log, pi, sqrt

# --- Black-Scholes ecrit a la main, pour un straddle (call + put, meme strike) ---

Straddle = namedtuple("Straddle", "price delta gamma vega theta")


def norm_cdf(x):
    return 0.5 * (1 + erf(x / sqrt(2)))


def norm_pdf(x):
    return exp(-0.5 * x * x) / sqrt(2 * pi)


def implied_forward(call, put, strike, rate, years):
    """Parite call-put : C - P = e^(-rT) (F - K)."""
    return strike + (call - put) * exp(rate * years)


def price_straddle(spot, forward, strike, years, vol, rate):
    """Prix et grecques, par unite d'indice. Theta est par an."""
    discount = exp(-rate * years)
    carry = discount * forward / spot          # vaut e^(-qT), q = dividendes
    spread = vol * sqrt(years)
    d1 = log(forward / strike) / spread + 0.5 * spread
    d2 = d1 - spread

    price = discount * (
        forward * (2 * norm_cdf(d1) - 1) - strike * (2 * norm_cdf(d2) - 1)
    )
    delta = carry * (2 * norm_cdf(d1) - 1)
    gamma = 2 * carry * norm_pdf(d1) / (spot * spread)
    vega = 2 * spot * carry * norm_pdf(d1) * sqrt(years)
    theta = -0.5 * gamma * spot ** 2 * vol ** 2  # Ito : le loyer du gamma
    return Straddle(price, delta, gamma, vega, theta)


def implied_vol(price, spot, forward, strike, years, rate):
    """Volatilite qui redonne le prix du marche (dichotomie). None si impossible."""
    low, high = 0.005, 4.0
    if not (
        price_straddle(spot, forward, strike, years, low, rate).price
        < price
        < price_straddle(spot, forward, strike, years, high, rate).price
    ):
        return None
    for _ in range(60):
        middle = 0.5 * (low + high)
        if price_straddle(spot, forward, strike, years, middle, rate).price < price:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


# --- Nettoyage des prix ---

class CleanOptionPrices(SecurityDataFilter):
    """Ne garde que les cotations d'options plausibles.

    Une transaction mal enregistree suffit a fausser le capital et a stopper le
    backtest. On valorise donc uniquement avec l'achat / la vente affiches. Les
    limites dependent du strike, jamais du fait que le prix nous arrange ou non.
    """

    MAX_PRICE = 0.6      # prix maximum, en part du strike
    MAX_SPREAD = 0.05    # ecart achat-vente maximum, en part du strike

    def __init__(self, rejected):
        super().__init__()
        self.rejected = rejected

    def filter(self, vehicle, data):
        strike = float(data.symbol.id.strike_price)
        if float(data.value) > self.MAX_PRICE * strike:
            if len(self.rejected) < 20:
                self.rejected.append(
                    f"{data.end_time} {data.symbol.value} : {float(data.value):.2f}"
                )
            return False
        if data.data_type != MarketDataType.QUOTE_BAR:
            return False
        if data.bid is None or data.ask is None:
            return False
        bid, ask = float(data.bid.close), float(data.ask.close)
        return 0 < bid <= ask and ask - bid <= self.MAX_SPREAD * strike


# --- Reglement a l'echeance ---

class SettlementFill(ImmediateFillModel):
    """Le jour du reglement, l'option vaut exactement ce que l'indice lui doit.

    Le reste du temps, execution normale : on vend au prix acheteur affiche.
    """

    def __init__(self, settlement_values):
        super().__init__()
        self.settlement_values = settlement_values

    def market_fill(self, asset, order):
        fill = super().market_fill(asset, order)
        value = self.settlement_values.get(str(asset.symbol))
        if value is not None:
            fill.fill_price = value
            fill.fill_quantity = order.quantity
            fill.status = OrderStatus.FILLED
        return fill


# --- La strategie ---

Snapshot = namedtuple("Snapshot", "time spot vol greeks hedge_price hedge_shares")


class ShortVolatility(QCAlgorithm):
    """Vente de volatilite sur le S&P 500, couverte en delta.

    Version 2 : on vend tous les mois et on garde les options jusqu'au reglement,
    pour ne plus payer l'ecart achat-vente a la sortie.
    """

    # --- Reglages fixes avant le lancement ---
    MIN_DAYS = 20        # on vend la premiere echeance mensuelle a plus de 20 jours
    NOTIONAL = 1.0       # indice couvert par les options / capital
    DELTA_BAND = 0.05    # on ne retouche la couverture qu'au-dela de 5 deltas
    MULTIPLIER = 100     # un contrat SPX = 100 fois l'indice

    def initialize(self):
        self.set_start_date(2012, 1, 1)
        self.set_end_date(2020, 12, 31)
        self.set_cash(1_000_000)
        self.set_brokerage_model(
            BrokerageName.INTERACTIVE_BROKERS_BROKERAGE, AccountType.MARGIN
        )

        self.settlement_values = {}
        self.rejected = []      # prix aberrants, affiches dans les logs a la fin
        self.add_security_initializer(self._prepare_option)

        self.spx = self.add_index("SPX", Resolution.MINUTE)
        self.spy = self.add_equity(
            "SPY", Resolution.MINUTE,
            data_normalization_mode=DataNormalizationMode.RAW,
        )
        self.set_benchmark(self.spy.symbol)
        self.chain_symbol = Symbol.create_canonical_option(
            self.spx.symbol, Market.USA, "?SPX"
        )

        self.legs = None        # (call, put) choisis
        self.contracts = 0      # nombre de straddles vendus (0 = pas encore ouvert)
        self.last = None        # etat de la veille, pour expliquer le gain
        self.attribution = dict.fromkeys(
            ["Theta", "Gamma", "Vega", "Delta", "Reste", "Derniere nuit"], 0.0
        )
        self.skipped_days = 0
        self.closing = False    # reglement demande, pas encore execute
        self.sold = 0           # nombre de straddles vendus

        self.schedule.on(
            self.date_rules.every_day(self.spy.symbol),
            self.time_rules.before_market_close(self.spy.symbol, 30),
            self._daily,
        )
        self.schedule.on(
            self.date_rules.every_day(self.spy.symbol),
            self.time_rules.after_market_open(self.spy.symbol, 5),
            self._settle_if_due,
        )

    def _prepare_option(self, security):
        if security.type == SecurityType.INDEX_OPTION and not security.symbol.is_canonical():
            security.set_data_filter(CleanOptionPrices(self.rejected))
            security.set_fill_model(SettlementFill(self.settlement_values))

    # --- 1. La routine quotidienne, 30 minutes avant la cloture ---

    def _daily(self):
        if self.closing:
            self._finish_close()
            return
        if self.contracts > 0:
            self._explain_and_hedge()
        elif self.contracts == 0:
            self._choose_legs()

    def on_data(self, data):
        # Un contrat ajoute n'a un prix qu'a la minute suivante
        if self.closing:
            self._finish_close()
        elif self.legs and self.contracts == 0:
            self._open()

    # --- 2. Ouvrir et regler le straddle ---

    def _choose_legs(self):
        """Call et put de meme strike, au plus pres du niveau de l'indice."""
        self._drop_legs()
        spot = self.spx.price
        limit = self.time.date() + timedelta(days=self.MIN_DAYS)
        symbols = [c.symbol for c in self.option_chain(self.chain_symbol)]
        symbols = [s for s in symbols if s.id.date.date() >= limit]
        if not symbols or spot <= 0:
            return

        expiry = min(s.id.date for s in symbols)
        calls, puts = {}, {}
        for s in symbols:
            if s.id.date == expiry:
                side = calls if s.id.option_right == OptionRight.CALL else puts
                side[float(s.id.strike_price)] = s
        strikes = calls.keys() & puts.keys()
        if not strikes:
            return

        strike = min(strikes, key=lambda k: abs(k - spot))
        self.legs = (calls[strike], puts[strike])
        for leg in self.legs:
            self.add_index_option_contract(leg, Resolution.MINUTE)

    def _open(self):
        state = self._read_market()
        if state is None:
            return
        size = floor(
            self.NOTIONAL * float(self.portfolio.total_portfolio_value)
            / (self.MULTIPLIER * state.spot)
        )
        if size < 1:
            return
        for leg in self.legs:
            self.market_order(leg, -size)
        self.contracts = size
        self.sold += 1
        self._hedge(state, force=True)
        self._remember(state)

    def _settle_if_due(self):
        """Le matin de l'echeance : options reglees en argent, couverture vendue."""
        if self.contracts == 0 or self.closing:
            return
        if self.time.date() < self._settlement().date():
            return
        spot, strike = float(self.spx.price), float(self.legs[0].id.strike_price)
        call_value, put_value = max(spot - strike, 0.0), max(strike - spot, 0.0)

        old, units = self.last, self.contracts * self.MULTIPLIER
        self.attribution["Derniere nuit"] += (
            -units * (call_value + put_value - old.greeks.price)
            + old.hedge_shares * (float(self.spy.price) - old.hedge_price)
        )
        for leg, value in zip(self.legs, (call_value, put_value)):
            self.settlement_values[str(leg)] = value
        self.closing = True
        for leg in self.legs:
            self.liquidate(leg)
        self._finish_close()

    def _finish_close(self):
        """On garde la couverture tant que les options ne sont pas toutes reglees."""
        if any(self.portfolio[leg].invested for leg in self.legs):
            return
        self.liquidate(self.spy.symbol)
        self.closing = False
        self.contracts = 0
        self.last = None
        self._drop_legs()

    def _drop_legs(self):
        if self.legs:
            for leg in self.legs:
                self.remove_security(leg)
        self.legs = None

    # --- 3. Lire le marche avec notre Black-Scholes ---

    def _read_market(self):
        prices = []
        for leg in self.legs:
            option = self.securities[leg]
            bid, ask = float(option.bid_price), float(option.ask_price)
            if bid <= 0 or ask < bid:
                return None
            prices.append(0.5 * (bid + ask))
        call, put = prices
        spot, hedge_price = float(self.spx.price), float(self.spy.price)
        strike = float(self.legs[0].id.strike_price)
        years = self._years_left()
        if years <= 0 or spot <= 0 or hedge_price <= 0:
            return None

        rate = float(self.risk_free_interest_rate_model.get_interest_rate(self.time))
        forward = implied_forward(call, put, strike, rate, years)
        vol = implied_vol(call + put, spot, forward, strike, years, rate)
        if vol is None:
            # Presque a l'echeance, l'option n'a plus de valeur temps mesurable :
            # on garde la derniere volatilite connue pour rester couvert
            if self.last is None:
                return None
            vol = self.last.vol
        greeks = price_straddle(spot, forward, strike, years, vol, rate)
        return Snapshot(self.time, spot, vol, greeks, hedge_price, 0)

    def _years_left(self):
        end = self._settlement().replace(hour=9, minute=30)
        return (end - self.time).total_seconds() / (365 * 86400)

    def _settlement(self):
        """Dernier jour de bourse a la date d'echeance ou juste avant.

        Jusqu'en 2015, l'echeance officielle est notee le samedi.
        """
        day = self.legs[0].id.date
        while not self.spy.exchange.hours.is_date_open(day):
            day -= timedelta(days=1)
        return day

    # --- 4. Couvrir le delta avec des actions SPY ---

    def _hedge(self, state, force=False):
        units = self.contracts * self.MULTIPLIER
        # On a vendu le straddle : notre delta est l'oppose, on le compense
        target = units * state.greeks.delta * state.spot / state.hedge_price
        held = float(self.portfolio[self.spy.symbol].quantity)
        gap = (target - held) * state.hedge_price / (units * state.spot)
        shares = round(target - held)
        if shares != 0 and (force or abs(gap) > self.DELTA_BAND):
            self.market_order(self.spy.symbol, shares)

    def _remember(self, state):
        held = float(self.portfolio[self.spy.symbol].quantity)
        self.last = state._replace(hedge_shares=held)

    # --- 5. Expliquer le gain du jour ---

    def _explain_and_hedge(self):
        state = self._read_market()
        if state is None:
            self.skipped_days += 1
            return
        old, units = self.last, self.contracts * self.MULTIPLIER
        move = state.spot - old.spot
        years = (state.time - old.time).total_seconds() / (365 * 86400)

        hedge = old.hedge_shares * (state.hedge_price - old.hedge_price)
        total = -units * (state.greeks.price - old.greeks.price) + hedge
        parts = {
            "Theta": -units * old.greeks.theta * years,
            "Gamma": -units * 0.5 * old.greeks.gamma * move ** 2,
            "Vega": -units * old.greeks.vega * (state.vol - old.vol),
            "Delta": -units * old.greeks.delta * move + hedge,
        }
        parts["Reste"] = total - sum(parts.values())
        for name, value in parts.items():
            self.attribution[name] += value
            self.plot("Explication du gain", name, self.attribution[name])
        self.plot("Volatilite", "Implicite", 100 * state.vol)

        self._hedge(state)
        self._remember(state)

    def on_end_of_algorithm(self):
        for name, value in self.attribution.items():
            self.log(f"{name} : {value:,.0f} $")
        self.log(f"Jours sans prix utilisable : {self.skipped_days}")
        self.log(f"Straddles vendus : {self.sold}")
        for line in self.rejected:
            self.log(f"Prix aberrant ignore : {line}")
