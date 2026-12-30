# Success rule, fixed 2026-12-30 before any V2, V3 or V4 test score was seen

**What had already run when this was written:** the four baselines, V0, V1 and their twins on test seeds 30 to 39, and the four V2 tuning runs on seeds 20 to 22. The first PROTOCOL.md was written before all of them. The V2 test run was in progress and its score had not been read. V1's gains over the rule and XGBoost were also known from the earlier failure loop.

"Our model" is the last version the keep rule in PROTOCOL.md retains. Its opponents are the latest-risk rule, XGBoost with all features (the stronger of the two), and its own classical twin.

- **GREEN:** our model beats all three on F2, with every 95% interval of the difference above zero, and this holds on clean, unused real data.
- **YELLOW:** it beats all three in cross-validation only, or it ties them (no interval wholly below zero) while adding something measurable against each one it does not beat. That means either fewer false alarms (interval of the difference wholly below zero) at the same recall (interval includes or is above zero, and mean recall no more than 0.02 lower), or at least 20% fewer trainable values.
- **RED:** anything else.

There is no clean, unused real data left: the ESA test set and the 599 extra events have both been opened. GREEN is therefore out of reach unless new real data is found. Whatever the score, the best possible result here is YELLOW.

**ESA challenge score** (lower is better). Our models give an alert, not a risk value, so every method gets the same fixed conversion, chosen now: an alerted event is assigned max(latest risk, -6), any other event min(latest risk, -6.001). Any score on the ESA test set is marked "not clean". It is reported, never used to choose.

This rule replaces the paper outputs in the first protocol. No paper is written.
