# HB102

Clean, lightweight rewrite of the Hex Blocks MT5 tool.

## Design

- `worker.py`
  Standalone executor process.
  Owns MT5 connection.
  Detects only new closed bars.
  Executes entries.
  Applies Strategy A monitoring on broker positions.

- `app.py`
  Passive Streamlit UI.
  Edits settings.
  Shows dashboard, deals, and event log.
  Does not run the executor loop.

## Key Differences From The Old Version

- No Streamlit-driven execution loop
- No spread gate
- Signal anchor price is the signal bar close
- Strategy A loss/recovery trigger watches the broker buy price (`ask`), then moves TP to the actual broker open price
- Broker entry price is tracked separately for audit
- Runtime state is separated from settings

## Files

- `hb102/models.py`
  Settings and runtime models
- `hb102/storage.py`
  JSON/parquet storage
- `hb102/engine.py`
  Hex Blocks dataset + live snapshot logic
- `hb102/strategy.py`
  Strategy A target and recovery rules
- `hb102/mt5_client.py`
  MT5 wrapper
- `hb102/worker_service.py`
  Standalone executor and position monitor

## Run

```powershell
python -m pip install -r requirements.txt
python worker_guard.py
```

In another terminal:

```powershell
streamlit run app.py
```

Manual worker run for debugging:

```powershell
python worker.py --once
```

## Notes

- Add symbols in the UI first.
- Start the worker after saving MT5 mirror settings.
- Set per-symbol `Target Profit` above 0 to let the worker calculate volume from
  the signal entry price to take profit in the MT5 account currency. The worker
  will not open new live entries for a symbol whose `Target Profit` is 0.
- The dashboard does not use timed auto-refresh. Use `Refresh Completed Cycle` to
  reload dashboard data only after the worker has finished its cycle.
- Use `python worker_guard.py` for normal operation. It restarts the worker if it exits or stops heartbeating.
- Runtime `data/` and `output/` are stored in `%LOCALAPPDATA%\\HB102` by default to avoid OneDrive file locks.
- The worker updates:
  - `%LOCALAPPDATA%\\HB102\\output\\worker_state.json`
  - `%LOCALAPPDATA%\\HB102\\output\\deals_state.json`
  - `%LOCALAPPDATA%\\HB102\\output\\positions_state.json`
  - `%LOCALAPPDATA%\\HB102\\output\\events.jsonl`
  - `%LOCALAPPDATA%\\HB102\\data\\symbols\\*.parquet`
