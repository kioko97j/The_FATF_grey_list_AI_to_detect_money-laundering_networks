# Model card: MuleGNN

**Purpose.** Rank transactions and group them into cases for review by a trained compliance officer.
**Not for.** Automatic filing, freezing accounts, refusing customers, or use as evidence of guilt.

**Model.** Two-layer edge-classification GNN (GINE layers) with reverse messages, ego IDs, port numbers and edge updates from Multi-GNN, plus account types,
cross-institution encoding, time-gap encoding and a joint mule-account head. The hybrid version adds engineered graph features.

**Training data.** KenyaAMLSim only. No real customer data. Split 60/20/20 by time; thresholds are set on the validation period.

**Performance.** See `results/<dataset>/RESULTS.md`. Headline metrics are PR-AUC and laundering-class F1, never accuracy.

**Known limits**
- Patterns, amounts and timings are mostly assumptions (see the typology catalogue). Expect performance on real data to be lower.
- The test period holds only a few dozen laundering groups, so small differences between models are not meaningful.
- The same criminal organisations appear in the training and test periods. Account identity is not a model input, but this is easier than meeting new groups.
- Simulated labels are complete. Real labels are not, so partner data will need positive-unlabelled methods.
- The grounding check catches invented facts in drafts. It does not catch a true fact attached to the wrong party.

**Fairness.** `explain.json` reports false-alert rates by county and age band. The simulator has no built-in bias between counties, so this only proves the check
runs. It must be repeated on partner data.

**Human oversight.** Every draft is marked as not filed. The dashboard requires a written reason for each decision and logs it.

**Law.** Data Protection Act, 2019 (partner data stays on the partner's premises); Proceeds of Crime and Anti-Money Laundering Act (STR confidentiality, no tipping off).
