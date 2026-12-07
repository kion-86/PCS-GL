# Dataset Preparation & SHA-256 Verification

`PCS-GL` evaluates generative augmentation and spatiotemporal forecasting on two publicly available regional EV charging benchmarks in Shenzhen, China: **ST-EVCDP** (5-minute resolution) and **UrbanEV** (1-hour resolution). No proprietary data are required.

---

## 1. Upstream Public Sources

1. **ST-EVCDP** (*247 charging zones, 30 days, 8,640 steps at 5-min intervals*):  
   - Official Repository: <https://github.com/IntelligentSystemsLab/ST-EVCDP>
2. **UrbanEV** (*275 charging zones, 6 months, 4,344 steps at 1-hour intervals*):  
   - Official Repository: <https://github.com/IntelligentSystemsLab/UrbanEV>

---

## 2. Expected Directory Layout

Place the four standardized input files per dataset under `data/` at the repository root (or point the environment variable `PCSGL_DATA_ROOT` to an external data folder):

```text
PCS-GL/
└── data/
    ├── ST-EVCDP/
    │   ├── demand.npy      # float32 array, shape (8640, 247), occupancy ratio in [0, 1]
    │   ├── price.csv       # shape (8640, 248) including timestamp index column + 247 zone columns
    │   ├── adj.csv         # shape (247, 248) binary physical adjacency matrix with zone headers
    │   └── adj_poi.csv     # shape (247, 248) POI functional cosine-similarity matrix in [0, 1]
    └── UrbanEV/
        ├── demand.npy      # float32 array, shape (4344, 275), occupancy ratio in [0, 1]
        ├── price.csv       # shape (4344, 276) including timestamp index column + 275 zone columns
        ├── adj.csv         # shape (275, 276) binary physical adjacency matrix with zone headers
        └── adj_poi.csv     # shape (275, 276) POI functional cosine-similarity matrix in [0, 1]
```

### Variable Conventions

- **Normalized Regional Demand (`demand.npy`)**: Station-aggregated charging occupancy divided by total zone pile capacity (`occupancy / pile_capacity`), clipped to $[0, 1]$ and stored in chronological row order `(T, N)` as `float32`.
- **Time-of-Use Electricity Price (`price.csv`)**: Zone-level total charging tariff (electricity + service fee, RMB/kWh). Standardized inside `common.load_dataset_splits()` using **training-prefix (`70%`) mean and standard deviation only**.
- **Physical & Functional Priors (`adj.csv`, `adj_poi.csv`)**: Static spatial metadata (zone coordinates and POI category vectors) independent of demand/price time series. Column ordering across `price.csv`, `adj.csv`, and `adj_poi.csv` must match identically.

---

## 3. Frozen Input SHA-256 Checksums

By default, `code/pragmatic_r1/common.py` verifies exact SHA-256 hashes against [`configs/frozen_input_sha256.json`](../configs/frozen_input_sha256.json) before any training or evaluation:

| Dataset | File | Shape | SHA-256 Digest |
|---|---|---|---|
| `ST-EVCDP` | `demand.npy` | `(8640, 247)` | `2ad3122c75ba09500fa7303b83fce6dcb285c79ce9afff2ece07620c574efbd5` |
| `ST-EVCDP` | `price.csv` | `(8640, 248)` | `cd54a2faca07931d272b3e6bb8b096680d5d45b5ef6bf43d3f85c00585e5bff6` |
| `ST-EVCDP` | `adj.csv` | `(247, 248)` | `68cace5692dadc4b6d962451949b80495afcf8d28326b265a179cbbc32ef5185` |
| `ST-EVCDP` | `adj_poi.csv` | `(247, 248)` | `832b160f6e993b65607abc10ff7601da143269d3375f561d8b970a460303037a` |
| `UrbanEV` | `demand.npy` | `(4344, 275)` | `aeccfb78d44194a917553462f6f27cfb3b24676e4ed3d51c618592f91778a2f4` |
| `UrbanEV` | `price.csv` | `(4344, 276)` | `3817f04b21263427274e8eff35440ee2eb487445c4cd9eaf00acc8b0df66201d` |
| `UrbanEV` | `adj.csv` | `(275, 276)` | `55791780500141bb7183b50b4ac118b703e2fff19bf83832445bffab5d60069d` |
| `UrbanEV` | `adj_poi.csv` | `(275, 276)` | `db4b02b699de28b98ac0445a2b1503a14636198b9dad81c59e32a861adf5c677` |

> **Tip**: If you regenerate the CSV files on a different OS (e.g., CRLF vs. LF line endings) and wish to bypass strict hash matching while keeping all tensor shape/column checks active, set `PCSGL_SKIP_HASH_CHECK=1`.
