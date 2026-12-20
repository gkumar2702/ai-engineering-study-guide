"""Why a retried side-effecting tool call needs an idempotency key (topic 3 teaching notes).
Run: python idempotency.py"""
import uuid

class PaymentAPI:
    """The provider processes the refund, but the reply is lost on the first call (a timeout)."""
    def __init__(self):
        self.refunds, self.seen, self.calls = [], {}, 0

    def refund(self, order_id, amount, idempotency_key=None):
        self.calls += 1
        if idempotency_key in self.seen:                 # same key: return the first result, do nothing
            return self.seen[idempotency_key]
        result = {"refund_id": f"RF-{len(self.refunds) + 1}", "amount": amount}
        self.refunds.append(result)
        if idempotency_key:
            self.seen[idempotency_key] = result
        if self.calls == 1:
            raise TimeoutError("no reply within 5 s")    # processed, but the caller never hears back
        return result

def refund_with_retry(api, order_id, amount, key=None, attempts=3):
    for _ in range(attempts):
        try:
            return api.refund(order_id, amount, idempotency_key=key)
        except TimeoutError:
            continue                                     # retry: did the first call go through? we can't tell

for label, key in [("no key", None), ("with key", str(uuid.uuid4()))]:
    api = PaymentAPI()
    print(f"{label:<9} -> returned {refund_with_retry(api, 'A100', 49.99, key)}, refunds issued: {len(api.refunds)}")
