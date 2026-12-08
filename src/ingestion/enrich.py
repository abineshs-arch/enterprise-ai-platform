"""External REST API enrichment: live exchange rates to convert USD/EUR orders into INR.
Handles timeouts, HTTP status errors, connection errors and bad JSON, then falls back to
fixed rates so the pipeline never breaks. `status` records what happened."""
import requests

FALLBACK = {"INR": 1.0, "USD": 1 / 84, "EUR": 1 / 91}      # units of currency per 1 INR


class ExchangeRateClient:
    URL = "https://open.er-api.com/v6/latest/INR"

    def __init__(self, timeout=5, session=None):
        self.timeout = timeout
        self.session = session or requests.Session()
        self.status = "not fetched"
        self.rates = self.fetch()

    def fetch(self):
        try:
            r = self.session.get(self.URL, timeout=self.timeout)
            r.raise_for_status()                              # 4xx / 5xx -> HTTPError
            data = r.json()
            if data.get("result") != "success":
                raise ValueError(f"API result: {data.get('result')}")
            rates = {c: float(data["rates"][c]) for c in FALLBACK}
            self.status = f"live rates (HTTP {r.status_code}), updated {data.get('time_last_update_utc', '?')}"
            return rates
        except requests.Timeout:
            self.status = f"timeout after {self.timeout}s - using fallback rates"
        except requests.HTTPError as e:
            self.status = f"HTTP error {e.response.status_code if e.response is not None else '?'} - using fallback rates"
        except requests.ConnectionError:
            self.status = "connection error - using fallback rates"
        except (ValueError, KeyError) as e:
            self.status = f"bad API response ({e}) - using fallback rates"
        return dict(FALLBACK)

    def to_inr(self, amount, currency):
        if currency not in self.rates:
            raise ValueError(f"unknown currency {currency}")
        return amount / self.rates[currency]


if __name__ == "__main__":
    client = ExchangeRateClient()
    print("status:", client.status)
    print("1 USD =", round(client.to_inr(1, "USD"), 2), "INR | 1 EUR =", round(client.to_inr(1, "EUR"), 2), "INR")
    print("timeout test:", ExchangeRateClient(timeout=0.0001).status)