"""
Smoke test — runs run_decision on all synthetic loan requests.
For each, prints: final recommendation, whether conflict occurred, tokens, time.
At least two cases should trigger conflict resolution.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from src.pipeline import run_decision


def main():
    print("=" * 70)
    print("Multi-Agent Financial AI — Smoke Test")
    print("=" * 70)

    with open(config.LOAN_REQUESTS_PATH) as f:
        requests = json.load(f)

    print(f"Running {len(requests)} synthetic loan requests...\n")

    results = []
    conflicts_triggered = 0

    for i, req in enumerate(requests):
        print(f"[{i+1}/{len(requests)}] {req['request_id']} — {req.get('label', '?')}")
        print(f"  Applicant: {req.get('applicant_name', '?')}")
        print(f"  Loan: ₹{req.get('loan_amount_inr', 0):,.0f} | {req.get('purpose', '?')}")

        try:
            start = time.perf_counter()
            decision = run_decision(req)
            elapsed = (time.perf_counter() - start)

            conflict_str = "YES ⚡" if decision.conflict.detected else "no"
            if decision.conflict.detected:
                conflicts_triggered += 1

            print(f"  → Recommendation: {decision.recommendation.value}")
            print(f"  → Conflict: {conflict_str}")
            print(f"  → Agreement: {decision.metrics.agreement_signal}")
            print(f"  → Tokens: in={decision.metrics.total_tokens_in}, out={decision.metrics.total_tokens_out}")
            print(f"  → Time: {elapsed:.1f}s")

            if decision.conflict.detected:
                print(f"  → Conflict detail: {decision.conflict.description}")
                print(f"  → Resolution: {decision.conflict.resolution[:120]}...")

            results.append({
                "id": req["request_id"],
                "label": req.get("label"),
                "recommendation": decision.recommendation.value,
                "conflict": decision.conflict.detected,
                "tokens_in": decision.metrics.total_tokens_in,
                "tokens_out": decision.metrics.total_tokens_out,
                "time_s": round(elapsed, 1),
            })

        except Exception as exc:
            print(f"  ERROR: {exc}")
            results.append({
                "id": req["request_id"],
                "label": req.get("label"),
                "error": str(exc),
            })

        print()
        # Sleep to stay under free-tier per-minute rate limit
        if i < len(requests) - 1:
            time.sleep(config.SMOKE_TEST_SLEEP)

    # Summary
    print("=" * 70)
    print("SMOKE TEST SUMMARY")
    print("=" * 70)
    ok = [r for r in results if "error" not in r]
    errors = [r for r in results if "error" in r]
    print(f"Completed: {len(ok)}/{len(requests)} | Errors: {len(errors)}")
    print(f"Conflicts triggered: {conflicts_triggered}/{len(requests)}")

    if conflicts_triggered >= 2:
        print("✓ PASS — at least 2 conflict resolutions triggered (required by DoD §8)")
    else:
        print("✗ FAIL — fewer than 2 conflicts triggered. Check synthetic request design.")

    print("\nResults by request:")
    for r in results:
        if "error" in r:
            print(f"  {r['id']:10} ERROR: {r['error'][:60]}")
        else:
            cf = "CONFLICT" if r["conflict"] else "       "
            print(
                f"  {r['id']:10} {r['recommendation']:28} {cf} "
                f"tokens={r['tokens_in']+r['tokens_out']:5} t={r['time_s']}s"
            )


if __name__ == "__main__":
    main()
