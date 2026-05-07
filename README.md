```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
mkdir -p data outputs/figures outputs/tables
```

```bash
# Put these World Bank CSV files inside data/ before running:
# API_IT.NET.USER.ZS_*.csv
# API_NY.GDP.PCAP.CD_*.csv
# API_IT.CEL.SETS.P2_*.csv
```

```bash
python src/main.py --data-dir data --out-dir outputs
```
