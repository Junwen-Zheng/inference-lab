# Arrival-rate results

Qwen2.5-1.5B on Apple M4 / 16 GB, native llama.cpp Metal. The saved probe has
27 cases: 252 scheduled arrivals, 209 successful responses, 43 client inflight
rejections, zero request failures and zero scheduler misses. All 108 warmups
succeeded. The host ran on battery, from 79% to 74%.

![Verified arrival-rate results](charts.svg)

At 2 requests/s, Q4 served 48/48 scheduled arrivals across three short cases;
batched F16 served 35/48 and serial F16 served 21/48. Each case schedules for
eight seconds. This is an overload probe, not a sustained-capacity guarantee.
Latency describes successful responses; read it alongside client drops.

[HTML report](report.html) · [Per-run CSV](results.csv) ·
[Validation record](validation.json) · [Original evidence](../../evidence/day25-metal-offered/README.md)

Regenerate with `make offered-report`; see [commands and definitions](../../day26-offered-report.md).
No model run or download is needed. Hashes establish unsigned consistency,
not independent authenticity.
