# Typology catalogue (working draft)

Every pattern the simulator injects, its parameters, and the evidence behind it. **Status is "assumption" until a source or interview is
recorded.** The examiners' first question about a simulator is "how do you know?", and this table is the answer.

| Pattern (code name) | What happens | Parameters now | Evidence status |
|---|---|---|---|
| `fan_out` | One bank account pays 10-29 mule wallets | gaps of minutes | Assumption. Named in the guide, section 4.2 |
| `cashout_smurfing` | 5-15 mules are paid, each cashes out at 1-3 agents | 2-10% commission kept | Assumption |
| `paybill_layering` | Mules pay a controlled till, which is swept to a shell business | 5-15 mules | Assumption |
| `bank_wallet_pingpong` | Bank to wallet to bank, across 2-4 people | up to KES 240,000 | Assumption |
| `scatter_gather` | 5-17 wallets paid, then all pay one business account | 2-10% commission | Assumption |
| `rapid_passthrough` | Chain of 3-6 wallets, then cash-out | 40% of the normal gap | Assumption |
| `cycle` | Funds return to the first account through 2-5 wallets | | Assumption |

Shared parameters (all assumptions): total per episode is log-normal, median KES 110,000; typical gap between hops is log-normal, median 30 minutes;
60% of episodes start with 1-4 cash deposits; half of mules (where available) hold recently opened wallets.

## Lawful look-alikes (hard negatives)
Casual wages (weekly fan-out), chama contributions and payout (fan-in, then forwarded), harambee fundraising (fan-in, then banked), traders paying a supplier
soon after being paid (pass-through), monthly salaries. Ask officers which lawful behaviour fills their alert queue, and add it.

## Sources to work through
- ESAAMLG Mutual Evaluation Report of Kenya, September 2022 (on the CBK website): risk chapter, Immediate Outcomes 4, 6 and 7
- Financial Reporting Centre annual reports; Kenya National Risk Assessment
- Published money laundering judgments (Kenya Law)
- 10-15 compliance officer interviews (after ethics approval and the NACOSTI permit)

## Calibration
| Quantity | Target | Source | Status |
|---|---|---|---|
| Agent cash value per active customer per month | KES 15,385 | CBK total Jan-Nov 2025 (Business Daily, 14 Jan 2026) / 44.4m active customers (concept note) | See calibration.json (within 5%) |
| Customers per agent | 102.5 | KNBS 2025: 51.4m subscribers, 501,399 agents | Not met in small runs (67), by design |
| Wallet limits | KES 250,000 per transaction, 500,000 per day | CBK / Safaricom, Aug-Sept 2023 | Enforced; daily limit on lawful traffic only |
| Number of agent transactions per month | | CBK monthly table | **Missing: the CBK page could not be read automatically. Look it up by hand** |
| Incomes, personas, activity rates, bank ownership | | FinAccess survey | **Assumption: replace with survey values** |

Business Daily also reports "4.7 million active agents". That is about nine times the KNBS count, so it was not used.
