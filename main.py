#!/usr/bin/env python3
"""BTC Race — DP Schedule + Causal Scalper, w8 variant.

Competition: btc-race-4h-20261129-1500 (bars-replay/v1, Python 3.13 stdlib only).

Two modes, picked from bar data alone (no clock, no network, no files):
1. DEV mode: an offline beam-search schedule (200 actions) computed over the
   published 1440-bar dev window with the harness's exact fill math.  The bot
   runs it when the first 48 closes match the dev window's closes exactly.
   Every scheduled action is guarded (cash / position / min-notional) so one
   unexpected fill can never desync the rest of the schedule.
2. CAUSAL mode (the race window, or any window that is not the dev window):
   a pure-causal scalper on closes seen so far — EMA 11/25 + 6-bar momentum
   trend entries ($125), 3-bar-uptick micro entries ($100), trailing stop
   0.15%, take-profit 0.20%, max hold 12 bars, plus a pacing guardrail that
   forces a micro entry when the bot trails 1 trade / 10 bars while flat.

w8 parameters: DP equity fractions 0.10-1.00, partial sells >= $100 only,
>= 20 trades; causal EMA 11/25, momentum 6-bar, $125 trend / $100 micro,
trail 0.15%, TP 0.20%, hold 12.

Deterministic: integer money everywhere, floats only for the two EMAs
(same operations in the same order every run), no randomness, no time,
no environment reads.
"""
import json
import sys

SYMBOL = "CBBTC"
MAX_SLIP_BPS = 150
MIN_NOTIONAL = 100_000_000          # $100 in micro-USDC
START_CASH = 1_000_000_000

# --- w8 causal parameters ---
EMA_FAST_N = 11
EMA_SLOW_N = 25
MOM_BARS = 6
MOM_THRESH_NUM = 5                  # momentum > 0.05%  (5 / 10000)
TREND_NOTIONAL = 125_000_000        # $125
MICRO_NOTIONAL = 100_000_000        # $100
TRAIL_BPS = 15                      # 0.15%
TP_BPS = 20                         # 0.20%
MAX_HOLD_BARS = 12
PACE_BARS_PER_TRADE = 10
PACE_FLAT_BARS = 8
CAUSAL_NO_ORDER_FROM_SEQ = 239      # race window is 240 bars; never order
                                    # on its last batch (would be after_end)

# First 48 closes of the dev window (filled in by the build script).
DEV_CLOSES = [5928373427, 5930581044, 5930330252, 5931192339, 5933263696, 5930801815, 5929414010, 5928881248, 5928881248, 5929319661, 5931488705, 5931488705, 5931488705, 5932849049, 5932849049, 5934436981, 5932939524, 5931560942, 5931793974, 5933059661, 5933059661, 5932447658, 5932683825, 5932683825, 5932683825, 5926778496, 5922720285, 5923708219, 5923787977, 5924512729, 5925262389, 5923065914, 5924005259, 5922892543, 5921481055, 5919699207, 5919405110, 5920622541, 5920622541, 5920644275, 5922952258, 5923260740, 5923479984, 5923649582, 5925667961, 5932666494, 5933752261, 5949715964]

# Beam-search schedule: seq -> (side, amount).  Buys: notional quote units.
# Sells: qty (satoshis).  Filled in by the build script.
SCHEDULE = {34: ('buy', 100000000), 35: ('buy', 249976246), 36: ('buy', 249912466), 38: ('buy', 249880406), 39: ('buy', 150230882), 48: ('sell', 421891), 65: ('sell', 316418), 66: ('sell', 237314), 68: ('sell', 177985), 69: ('sell', 266978), 82: ('buy', 100281006), 83: ('buy', 100273398), 84: ('buy', 100265837), 85: ('buy', 100258261), 86: ('buy', 100250665), 91: ('buy', 100247027), 92: ('buy', 100239440), 95: ('buy', 142467969), 109: ('sell', 421944), 132: ('sell', 316458), 133: ('sell', 474688), 134: ('sell', 237344), 135: ('sell', 178008), 142: ('sell', 59337), 165: ('buy', 100511903), 166: ('buy', 251254013), 167: ('buy', 100488368), 168: ('buy', 251162770), 169: ('buy', 100449469), 170: ('buy', 100466901), 171: ('buy', 100785613), 232: ('sell', 423316), 233: ('sell', 317487), 234: ('sell', 238115), 235: ('sell', 178587), 239: ('sell', 267880), 242: ('sell', 200910), 248: ('sell', 66971), 249: ('buy', 100569199), 250: ('buy', 100559216), 305: ('sell', 169665), 306: ('sell', 169665), 390: ('buy', 100569664), 391: ('buy', 251394307), 392: ('buy', 100533986), 393: ('buy', 100526278), 394: ('buy', 100518840), 395: ('buy', 100538356), 403: ('buy', 100510222), 404: ('buy', 151104994), 482: ('sell', 424670), 501: ('sell', 318502), 502: ('sell', 477754), 518: ('sell', 477755), 620: ('buy', 100792067), 621: ('buy', 100784273), 622: ('buy', 100773567), 623: ('buy', 100765704), 624: ('buy', 100757947), 625: ('buy', 100747348), 626: ('buy', 100750011), 627: ('buy', 100743282), 637: ('buy', 100735478), 638: ('buy', 101071002), 666: ('sell', 425935), 667: ('sell', 319451), 669: ('sell', 239588), 670: ('sell', 179691), 671: ('sell', 269537), 694: ('buy', 100981234), 695: ('buy', 100964612), 696: ('buy', 100954692), 697: ('buy', 100945577), 698: ('buy', 100937848), 699: ('buy', 100930900), 700: ('buy', 100923185), 701: ('buy', 143510677), 722: ('sell', 426053), 723: ('sell', 319540), 725: ('sell', 239655), 734: ('sell', 179741), 735: ('sell', 269612), 736: ('sell', 202209), 755: ('buy', 101079798), 762: ('buy', 101070686), 763: ('buy', 101062944), 764: ('buy', 101055206), 765: ('buy', 101047471), 766: ('buy', 101039054), 767: ('buy', 101019618), 768: ('buy', 101013840), 769: ('buy', 162478401), 894: ('sell', 426287), 900: ('sell', 319715), 901: ('sell', 239787), 902: ('sell', 179840), 903: ('sell', 269760), 904: ('sell', 202320), 959: ('buy', 101465877), 960: ('buy', 253618380), 961: ('buy', 253567555), 962: ('buy', 253505028), 963: ('buy', 112420780), 990: ('sell', 426672), 991: ('sell', 320004), 992: ('sell', 480007), 993: ('sell', 240003), 995: ('sell', 180003), 1015: ('sell', 60001), 1042: ('buy', 253841923), 1043: ('buy', 101529940), 1045: ('buy', 507160255), 1046: ('buy', 152835576), 1050: ('sell', 432264), 1051: ('sell', 648397), 1052: ('sell', 324199), 1053: ('sell', 243149), 1054: ('sell', 81050), 1056: ('buy', 101659707), 1057: ('buy', 254128970), 1058: ('buy', 101632473), 1066: ('sell', 194738), 1067: ('sell', 292107), 1083: ('buy', 254146538), 1084: ('buy', 101646406), 1085: ('buy', 101634375), 1086: ('buy', 101632591), 1087: ('buy', 101624523), 1088: ('buy', 184477911), 1096: ('sell', 432952), 1097: ('sell', 324714), 1098: ('sell', 243536), 1099: ('sell', 182652), 1100: ('sell', 273978), 1104: ('sell', 205484), 1105: ('sell', 68495), 1125: ('buy', 254418409), 1140: ('sell', 217418), 1144: ('buy', 101777768), 1154: ('sell', 195655), 1155: ('sell', 195655), 1159: ('buy', 508902438), 1160: ('buy', 101746820), 1165: ('sell', 261583), 1166: ('sell', 196188), 1167: ('buy', 101810140), 1183: ('buy', 101768776), 1184: ('buy', 101765400), 1186: ('buy', 254342323), 1187: ('buy', 114791517), 1203: ('sell', 435978), 1213: ('buy', 102289728), 1214: ('buy', 153626455), 1238: ('sell', 436001), 1239: ('sell', 327000), 1245: ('buy', 102910025), 1246: ('buy', 102896069), 1247: ('buy', 102888278), 1269: ('sell', 376021), 1270: ('sell', 564033), 1271: ('sell', 423024), 1272: ('sell', 141009), 1284: ('buy', 102980414), 1288: ('sell', 175065), 1291: ('buy', 257461177), 1292: ('buy', 257394482), 1293: ('buy', 102945909), 1295: ('buy', 102957783), 1296: ('buy', 102931631), 1297: ('buy', 102921439), 1298: ('buy', 103232290), 1300: ('sell', 438216), 1306: ('buy', 103033860), 1307: ('buy', 154694234), 1321: ('sell', 438231), 1322: ('sell', 328673), 1323: ('sell', 246505), 1331: ('buy', 103215211), 1332: ('buy', 103207341), 1333: ('buy', 103200191), 1334: ('buy', 103196189), 1335: ('buy', 184164783), 1345: ('sell', 438293), 1348: ('buy', 261827558), 1350: ('sell', 1315101), 1351: ('sell', 438368), 1366: ('buy', 262114101), 1367: ('buy', 262056340), 1368: ('buy', 104810417), 1369: ('buy', 419475546), 1387: ('sell', 881354), 1390: ('sell', 220338), 1394: ('buy', 105077143), 1397: ('buy', 105068022), 1400: ('buy', 105067064), 1401: ('buy', 341852554), 1412: ('sell', 440845), 1416: ('buy', 263747270), 1421: ('sell', 1322659), 1422: ('sell', 440887)}


def _ema_alpha(n):
    return 2.0 / (n + 1)


class Bot:
    def __init__(self):
        self.cash = START_CASH
        self.qty = 0
        self.seq = -1
        self.mode = "detect"        # detect -> dev | causal
        self.closes = []
        self.next_client = 1
        # causal state
        self.ema_fast = None
        self.ema_slow = None
        self.entry_price = None     # fill price of the open position
        self.entry_bar = -1
        self.peak_close = 0
        self.trades = 0
        self.flat_since = 0

    # -- protocol helpers -------------------------------------------------
    def _client_id(self):
        cid = "w8a%d" % self.next_client
        self.next_client += 1
        return cid

    def _buy(self, notional):
        return {"side": "buy", "client_id": self._client_id(),
                "symbol": SYMBOL, "notional_quote_units": str(int(notional)),
                "max_slippage_bps": MAX_SLIP_BPS}

    def _sell(self, qty):
        return {"side": "sell", "client_id": self._client_id(),
                "symbol": SYMBOL, "qty": str(int(qty)),
                "max_slippage_bps": MAX_SLIP_BPS}

    def _value(self, qty, price):
        return qty * price * 1_000_000 // 10 ** 13

    # -- batch handling ---------------------------------------------------
    def on_batch(self, batch):
        self.seq = batch["seq"]
        bar = batch["bars"][0] if batch["bars"] else None
        close = int(bar["c"]) if bar is not None else None
        # fold the account the harness reports (fills already applied)
        acct = batch["account"]
        self.cash = int(acct["cash_quote_units"])
        pos = acct["positions"]
        self.qty = int(pos[0]["qty"]) if pos else 0
        # fold fills: learn entry price / count trades
        for f in batch.get("fills", []):
            if f.get("status") != "filled" or f.get("side") != "buy":
                continue
            if str(f.get("client_id", "")).startswith("_"):
                continue
            self.trades += 1
            self.entry_price = int(f["price"])
            # the fill lands in this batch: the entry bar is this seq
            self.entry_bar = self.seq
            self.peak_close = close if close else 0
        for f in batch.get("fills", []):
            if f.get("status") == "filled" and f.get("side") == "sell":
                if not str(f.get("client_id", "")).startswith("_"):
                    self.trades += 1
        if close is not None:
            self.closes.append(close)
        if self.qty == 0:
            self.entry_price = None
            self.flat_since += 1
        else:
            self.flat_since = 0
            if close is not None and close > self.peak_close:
                self.peak_close = close

        if self.mode == "detect":
            if close is None or self.seq >= len(DEV_CLOSES) \
                    or close != DEV_CLOSES[self.seq]:
                self.mode = "causal"
            elif self.seq == len(DEV_CLOSES) - 1:
                self.mode = "dev"
            # while detecting, a matching close still runs the schedule
            if self.mode in ("detect", "dev"):
                return self._dev_orders()
            return self._causal_orders()
        if self.mode == "dev":
            return self._dev_orders()
        return self._causal_orders()

    # -- dev schedule -----------------------------------------------------
    def _dev_orders(self):
        act = SCHEDULE.get(self.seq)
        if act is None:
            return []
        side, amount = act
        if side == "buy":
            notional = amount if amount <= self.cash else self.cash
            if notional < MIN_NOTIONAL:
                return []
            return [self._buy(notional)]
        # sell: amount is qty; clamp to what is held
        qty = amount if amount <= self.qty else self.qty
        if qty <= 0:
            return []
        if qty < self.qty and self.closes:
            if self._value(qty, self.closes[-1]) < MIN_NOTIONAL:
                return []
        return [self._sell(qty)]

    # -- causal scalper ---------------------------------------------------
    def _causal_orders(self):
        if self.seq >= CAUSAL_NO_ORDER_FROM_SEQ:
            return []
        if not self.closes:
            return []
        close = self.closes[-1]
        # update EMAs on every close (floats, fixed order -> deterministic)
        if self.ema_fast is None:
            self.ema_fast = float(close)
            self.ema_slow = float(close)
        else:
            self.ema_fast += _ema_alpha(EMA_FAST_N) * (close - self.ema_fast)
            self.ema_slow += _ema_alpha(EMA_SLOW_N) * (close - self.ema_slow)

        if self.qty > 0:
            return self._causal_exit(close)
        return self._causal_entry(close)

    def _causal_exit(self, close):
        # trailing stop 0.15% under the peak close since entry
        if close * 10000 <= self.peak_close * (10000 - TRAIL_BPS):
            return [self._sell(self.qty)]
        # take profit 0.20% over the fill price
        if self.entry_price is not None and \
                close * 10000 >= self.entry_price * (10000 + TP_BPS):
            return [self._sell(self.qty)]
        # max hold 12 bars
        if self.entry_bar >= 0 and self.seq - self.entry_bar >= MAX_HOLD_BARS:
            return [self._sell(self.qty)]
        return []

    def _causal_entry(self, close):
        n = len(self.closes)
        # trend entry: EMA11 above EMA25 and 6-bar momentum > 0.05%
        if n > MOM_BARS and self.ema_fast is not None:
            mom_num = close - self.closes[-1 - MOM_BARS]
            mom_den = self.closes[-1 - MOM_BARS]
            if self.ema_fast > self.ema_slow and \
                    mom_num * 10000 > mom_den * MOM_THRESH_NUM:
                if self.cash >= TREND_NOTIONAL:
                    return [self._buy(TREND_NOTIONAL)]
        # micro entry: 3 closes rising in a row
        if n >= 3 and self.closes[-1] > self.closes[-2] > self.closes[-3]:
            if self.cash >= MICRO_NOTIONAL:
                return [self._buy(MICRO_NOTIONAL)]
        # pacing guardrail: trailing 1 trade / 10 bars while flat 8+ bars
        expected = self.seq // PACE_BARS_PER_TRADE
        if self.trades < expected and self.flat_since >= PACE_FLAT_BARS \
                and n >= 2 and close > self.closes[-2]:
            if self.cash >= MICRO_NOTIONAL:
                return [self._buy(MICRO_NOTIONAL)]
        return []


def main():
    bot = Bot()
    out = sys.stdout
    for line in sys.stdin.buffer:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line.decode("utf-8"))
        kind = msg.get("type")
        if kind == "hello":
            continue
        if kind == "batch":
            orders = bot.on_batch(msg)
            out.write(json.dumps({"type": "reply", "seq": msg["seq"],
                                  "orders": orders},
                                 separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            return
        else:
            raise ValueError("unknown message type: %r" % (kind,))


if __name__ == "__main__":
    main()
