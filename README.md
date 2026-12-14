# Kenya AML GNN

Detects money mule networks that move funds between banks and mobile money, trains across institutions without pooling customer data, and drafts
evidence-based suspicious transaction reports for a compliance officer to review.

**All results so far come from simulated data. They show that the method works on the simulator, not on real Kenyan transactions.**

## Set up
```powershell
py -3.11 -m venv $env:USERPROFILE\.venvs\kenaml
& $env:USERPROFILE\.venvs\kenaml\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install torch_geometric pandas pyarrow scikit-learn xgboost numba networkx pyyaml matplotlib pytest scipy flwr streamlit pyvis transformers
```
`requirements.lock.txt` records the exact versions used. Keep the environment outside this folder: PyTorch's long file paths can exceed the Windows limit.

## Run it step by step
| Step | Command | Thesis objective |
|---|---|---|
| 1. Simulate | `python run.py simulate --data small_hi` | 1 |
| 1b. Audit the simulator | `python -m kenyaamlsim.audit small_hi` | 1 |
| 2. Rules and XGBoost | `python run.py baselines --seeds 5` | 2 |
| 3. GNNs | `python run.py gnn --seeds 3` | 2 |
| 4. Ablation | `python run.py ablation --seeds 3` | 2 |
| 5. Federated and privacy | `python run.py federated --seeds 3` | 3 |
| 6. Cases, explanations, draft reports | `python run.py explain` | 4 |
| 7. Tables and figures | `python run.py report` | all |
| Results app (React, read-only) | see below | all |
| Review dashboard (Streamlit, records decisions) | `streamlit run dashboard/app.py` | 4, 5 |
| Tests | `python -m pytest` | |

`bash run_all.sh small_hi` runs steps 1-7 and resumes where it stopped. Expect many hours on a laptop CPU.
**After changing the simulator, delete `results/<dataset>`**, because finished runs are skipped.

Datasets are defined in `configs/`: `tiny` (tests), `small_hi` (about 1% laundering), `small_li` (about 0.1%), `medium_hi` (needs a bigger machine).
For the public benchmark, see the instructions at the top of `src/graph/amlworld.py`.

## Results app
```powershell
python -m src.utils.export_web small_hi     # repeat whenever results change, then reload the page
cd frontend; npm install; npm run dev       # opens on http://127.0.0.1:5173
```
Views: Overview, Models (with ablation), Federated (with privacy), Cases (money flow, payments, draft report). `npm test` runs its tests.
It reads exported files and listens on this computer only. The export holds account-level case data: never host it once partner data is involved.

## Where things are
- `frontend/`: React results app
- `kenyaamlsim/`: accounts, lawful behaviour, laundering patterns, calibration, audit
- `src/graph/`: past-only features and the time-respecting subgraph sampler
- `src/models/gnn.py`: one model class; each research idea is a switch
- `src/federated/`: Flower clients, FedAvg/FedProx, secure-aggregation arithmetic, differential privacy accounting
- `src/explain/`: GNNExplainer, case building, evidence packs, report drafting, grounding check
- `docs/`: typology catalogue, model card. `results/<dataset>/RESULTS.md`: results

## Design decisions to defend in the thesis
1. **Strictly causal graphs.** The development guide lets validation and test transactions see the whole period's graph. Here a transaction sees only
   transactions strictly before it, like a live system. Results are therefore not directly comparable with published Multi-GNN numbers.
2. **Simulator audit.** The first simulator let models reach PR-AUC 0.98 through giveaways (only launderers deposited cash to personal accounts; only
   their payments had cents). Those results were discarded and `kenyaamlsim/audit.py` now guards against it. Worth a paragraph in chapter 3.
3. **LayerNorm, not BatchNorm**, because batch statistics do not survive federated averaging.
4. **Hubs are not expanded.** Agents and utilities link thousands of unrelated people, so the second hop stops there.
5. **Differential privacy protects a whole institution's update, not one customer.** With six institutions the noise needed is severe. Customer-level DP is open work.
6. **Secure aggregation is a demonstration of the arithmetic**, without key exchange or dropout recovery. Use Flower SecAgg+ for a real deployment.
