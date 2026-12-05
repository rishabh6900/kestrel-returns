---
TO: Ritu Deshpande, Head of D2C Operations
FROM: Kestrel Returns Risk Project Team
DATE: 2026-12-04
RE: Returns Prediction — Recommendation
---

**THE DECISION**
Use the model to flag high-risk orders for a ₹45 confirmation call before dispatch — not an automatic hold. This avoids the 12% cancellation penalty that ops-policy §7 applies to orders held over 24 hours.

**THE NUMBER**
On recent orders (April–June 2026), our model correctly identifies 50% of returns before dispatch (36% of flagged orders actually return). Put simply: out of every 10 orders that will be returned, the model spots 5 of them in time to act.

**THE MONEY**

Option A — Confirmation calls (₹45 each, 35% return prevention):
  Monthly returns         : ~80 orders (11.4% of ~700 orders)
  Model correctly flags   : ~40 of those (plus ~72 good orders = ~112 calls)
  Calls placed            : ~112 × ₹45 = ₹5,040
  Returns prevented (35%) : ~14 × ₹1,150 = ₹16,100 saved
  Net monthly saving      : ₹16,100 - ₹5,040 call cost = ₹11,060

Option B — Hard holds (>24h, 12% cancellation risk):
  Good orders held/month  : ~72
  Orders lost to cancel   : ~72 × 12% = 8.6 orders × ₹3,200 = ₹27,520 lost
  Returns avoided (12%)   : ~5 × ₹1,150 = ₹5,750 saved (other ~35 still ship)
  Net monthly impact      : ₹5,750 saved - ₹27,520 cancellations = -₹21,770 (net loss)

Recommendation: Option A (calls) saves money and protects Shield VIP customers (22% of orders, highest lifetime value — holding their orders risks long-term churn).

**ON THE 95% TARGET**
A model that approves every order would score 88.6% by this measure while catching zero returns. The right question is not "how often is it right overall" but "how many returns does it catch, and at what cost." Our model catches half of all returns at launch — that is what moves the number on your P&L.

**WHAT TO DO NEXT WEEK**
1. Run confirmation calls on the highest-risk flagged orders (~28 calls/week)
2. Track whether called orders actually return at lower rates
3. After 2 weeks, compare: flagged vs unflagged return rates
4. Brief dispatch team: HIGH = call before ship, MEDIUM = review
5. Schedule model retraining in 6 weeks with fresh order data
