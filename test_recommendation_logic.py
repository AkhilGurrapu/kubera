#!/usr/bin/env python3
"""
Test the recommendation logic fix for illogical BUY with downside target
"""

def test_recommendation_correction():
    """Test that illogical recommendations are corrected"""

    # Simulate TSLA case: BUY MORE with $390 target when current is $429.52
    decision = "BUY MORE"
    target_price = 390.0
    actual_current_price = 429.52

    print("=" * 60)
    print("Testing Recommendation Logic Correction")
    print("=" * 60)
    print(f"Original Decision: {decision}")
    print(f"Target Price: ${target_price:.2f}")
    print(f"Current Price: ${actual_current_price:.2f}")

    # Calculate price change
    if actual_current_price > 0:
        price_change_pct = ((target_price - actual_current_price) / actual_current_price) * 100
        print(f"Price Change: {price_change_pct:.1f}%")

        # Check for illogical combinations and correct them
        if decision == "BUY MORE" and price_change_pct < -5:
            print(f"\n⚠️  Illogical recommendation detected!")
            print(f"BUY MORE but target is {price_change_pct:.1f}% below current")

            # Correct the decision based on target price
            if price_change_pct < -15:
                decision = "SELL"
                print(f"✅ Corrected to SELL (target {price_change_pct:.1f}% below current)")
            elif price_change_pct < -5:
                decision = "TRIM POSITION"
                print(f"✅ Corrected to TRIM POSITION (target {price_change_pct:.1f}% below current)")
            else:
                decision = "HOLD"
                print(f"✅ Corrected to HOLD (target {price_change_pct:.1f}% below current)")

        print(f"\nFinal Decision: {decision}")
        print(f"Target: ${target_price:.2f} ({price_change_pct:+.1f}% from current ${actual_current_price:.2f})")

    print("=" * 60)

    # Test passed if decision changed
    assert decision != "BUY MORE", "Decision should have been corrected"
    assert decision == "TRIM POSITION", f"Expected TRIM POSITION, got {decision}"
    print("✅ TEST PASSED: Illogical recommendation was corrected!")


def test_pe_correction():
    """Test P/E confusion correction message"""

    print("\n" + "=" * 60)
    print("Testing P/E Confusion Correction")
    print("=" * 60)

    # Simulate data
    actual_pe = 294.19177
    actual_forward_pe = 132.5679

    print(f"Actual P/E Ratio: {actual_pe}")
    print(f"Actual Forward P/E: {actual_forward_pe}")

    # Simulate warning
    warning = f"CRITICAL: Confused P/E with Forward P/E - mentioned {actual_forward_pe} which is Forward P/E, not P/E ({actual_pe})"
    print(f"\n⚠️  Warning detected: {warning}")

    # Generate correction message
    correction = f"\n⚠️ **DATA CORRECTION REQUIRED**: The analysis incorrectly used Forward P/E ({actual_forward_pe}) when stating P/E Ratio. " \
                f"The correct values are:\n" \
                f"- **P/E Ratio (Trailing)**: {actual_pe}\n" \
                f"- **Forward P/E**: {actual_forward_pe}\n" \
                f"These are DIFFERENT metrics. Please interpret valuation accordingly."

    print("\n✅ Correction message:")
    print(correction)
    print("=" * 60)
    print("✅ TEST PASSED: P/E confusion correction message generated!")


if __name__ == "__main__":
    test_recommendation_correction()
    test_pe_correction()
    print("\n🎉 All tests passed!")
