# datasets/

The raw data files are not stored in this repository. Download them from Kaggle (a free Kaggle account is needed;
for IEEE-CIS you also have to accept the competition rules) and place them here exactly like this:

```
datasets/
├── creditcard.csv                       PaySim (rename the downloaded file)
├── baf/
│   └── Base.csv                         BAF
└── ieee-fraud-detection/
    ├── train_transaction.csv            IEEE-CIS
    └── train_identity.csv               IEEE-CIS
```

| Dataset | Download link | File to keep | Save as |
|---|---|---|---|
| PaySim | https://www.kaggle.com/datasets/ealaxi/paysim1 | `PS_20174392719_1491204439457_log.csv` | `datasets/creditcard.csv` |
| BAF (Bank Account Fraud, NeurIPS 2022) | https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022 | `Base.csv` | `datasets/baf/Base.csv` |
| IEEE-CIS Fraud Detection | https://www.kaggle.com/competitions/ieee-fraud-detection/data | `train_transaction.csv`, `train_identity.csv` | `datasets/ieee-fraud-detection/` |

With the Kaggle command-line tool (`pip install kaggle`, then put your API token in `~/.kaggle/kaggle.json`):

```bash
kaggle datasets download -d ealaxi/paysim1 -p datasets --unzip
mv datasets/PS_20174392719_1491204439457_log.csv datasets/creditcard.csv
kaggle datasets download -d sgpjesus/bank-account-fraud-dataset-neurips-2022 -f Base.csv -p datasets/baf --unzip
kaggle competitions download -c ieee-fraud-detection -f train_transaction.csv -p datasets/ieee-fraud-detection
kaggle competitions download -c ieee-fraud-detection -f train_identity.csv -p datasets/ieee-fraud-detection
cd datasets/ieee-fraud-detection && unzip -o '*.zip' && rm -f *.zip && cd ../..
```

Then check that the files are the ones used in the thesis:

```bash
python tools/prepare_data.py
```

It compares every raw file with the SHA-256 fingerprints stored in `results/prepared_data/prepared/<dataset>/audit.json`
and rebuilds the prepared arrays. The expected fingerprints are also listed in section 9 of the main README.
