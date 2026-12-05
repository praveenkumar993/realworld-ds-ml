"""
===============================================================
 RealWorld-DS-ML | E-Commerce | Customer Segmentation
 File    : data_generator.py
 Purpose : Generate realistic e-commerce customer and
           transaction data for two-stage ML pipeline:
           Stage 1 — K-Means clustering (unsupervised)
           Stage 2 — Cluster membership prediction (supervised)
           Stage 3 — Churn prediction per segment

 Tables Generated:
   1. customers     — 50,000 customer profiles
   2. transactions  — 2,000,000 transaction records
   3. products      — 5,000 products across categories
   4. rfm_labels    — pre-computed RFM + churn labels

 Three Natural Segments (by design):
   Segment 0 — Low-value occasional buyers
     Recency   : 90-365 days since last purchase
     Frequency : 1-5 purchases per year
     Monetary  : ₹500 - ₹5,000 total spend
     Churn rate: 40%

   Segment 1 — Mid-value regulars
     Recency   : 30-90 days since last purchase
     Frequency : 6-20 purchases per year
     Monetary  : ₹5,000 - ₹50,000 total spend
     Churn rate: 15%

   Segment 2 — High-value loyalists
     Recency   : 1-30 days since last purchase
     Frequency : 20+ purchases per year
     Monetary  : ₹50,000 - ₹500,000 total spend
     Churn rate: 5%

 New Concepts Introduced:
   RFM (Recency, Frequency, Monetary)
   K-Means and DBSCAN clustering
   Silhouette score, elbow method, Davies-Bouldin index
   PCA for cluster visualisation
   Two-stage pipeline: unsupervised → supervised
   LIME for individual explanations
   Partial dependence plots
   MLflow experiment tracking
   Feature selection via mutual information
===============================================================
"""

import sqlite3
import pandas as pd
import numpy as np
from faker import Faker
import random
from datetime import date, timedelta
import os
import warnings
warnings.filterwarnings("ignore")

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
fake = Faker("en_IN")
Faker.seed(SEED)

N_CUSTOMERS    = 50_000
N_PRODUCTS     = 5_000
OBSERVATION_DATE = date(2024, 6, 30)   # the date we compute RFM from
HISTORY_START    = date(2022, 1, 1)    # transaction history starts here
CHURN_WINDOW     = 90                  # days of inactivity = churned

# ── Segment definitions ───────────────────────────────────────
SEGMENTS = {
    0: {
        "name"           : "low_value_occasional",
        "weight"         : 0.45,        # 45% of customers
        "recency_range"  : (90, 365),   # days since last purchase
        "freq_range"     : (1, 5),      # purchases per year
        "avg_order_range": (200, 1500), # INR per order
        "churn_rate"     : 0.40,
    },
    1: {
        "name"           : "mid_value_regular",
        "weight"         : 0.40,
        "recency_range"  : (30, 90),
        "freq_range"     : (6, 20),
        "avg_order_range": (800, 5000),
        "churn_rate"     : 0.15,
    },
    2: {
        "name"           : "high_value_loyalist",
        "weight"         : 0.15,
        "recency_range"  : (1, 30),
        "freq_range"     : (20, 60),
        "avg_order_range": (3000, 25000),
        "churn_rate"     : 0.05,
    },
}

CATEGORIES = {
    "Electronics"   : {"weight": 0.20, "avg_price": 15000},
    "Clothing"      : {"weight": 0.18, "avg_price": 1200},
    "Home & Kitchen": {"weight": 0.15, "avg_price": 2500},
    "Books"         : {"weight": 0.12, "avg_price": 400},
    "Sports"        : {"weight": 0.10, "avg_price": 1800},
    "Beauty"        : {"weight": 0.09, "avg_price": 800},
    "Grocery"       : {"weight": 0.08, "avg_price": 600},
    "Toys"          : {"weight": 0.05, "avg_price": 1200},
    "Automotive"    : {"weight": 0.03, "avg_price": 3500},
}

CITIES = {
    "Metro" : {
        "cities" : ["Mumbai","Delhi","Bangalore","Chennai","Hyderabad"],
        "weight" : 0.35,
    },
    "Tier1" : {
        "cities" : ["Pune","Ahmedabad","Jaipur","Surat","Lucknow"],
        "weight" : 0.30,
    },
    "Tier2" : {
        "cities" : ["Bhopal","Patna","Vadodara","Ludhiana","Nashik"],
        "weight" : 0.25,
    },
    "Tier3" : {
        "cities" : ["Mysuru","Jodhpur","Madurai","Raipur","Coimbatore"],
        "weight" : 0.10,
    },
}

PAYMENT_METHODS = ["UPI", "Credit Card", "Debit Card", "Net Banking", "COD"]


def rdate(s, e):
    return s + timedelta(days=random.randint(0, (e - s).days))


# ================================================================
#  TABLE 1 — PRODUCTS
# ================================================================

def generate_products():
    print("Generating products (5,000)...")
    records = []
    cat_names   = list(CATEGORIES.keys())
    cat_weights = [CATEGORIES[c]["weight"] for c in cat_names]

    for i in range(N_PRODUCTS):
        cat   = random.choices(cat_names, cat_weights)[0]
        price = round(
            CATEGORIES[cat]["avg_price"] * random.uniform(0.3, 3.0), 2
        )
        # Inject ~3% impossible prices
        if random.random() < 0.03:
            price = random.choice([-1.0, 0.0, 999999.0])

        records.append({
            "product_id"  : f"PRD{i+1:06d}",
            "product_name": fake.word().title() + " " + cat.split()[0],
            "category"    : cat,
            "price"       : price,
            "rating"      : round(random.uniform(1.0, 5.0), 1)
                            if random.random() > 0.05 else None,
            "is_active"   : int(random.random() > 0.08),
        })

    df = pd.DataFrame(records)
    print(f"  -> {len(df):,} rows | "
          f"{df['price'].lt(0).sum()} negative prices | "
          f"{df['rating'].isna().sum()} null ratings")
    return df


# ================================================================
#  TABLE 2 — CUSTOMERS
# ================================================================

def generate_customers():
    print("Generating customers (50,000)...")
    records = []

    tier_names   = list(CITIES.keys())
    tier_weights = [CITIES[t]["weight"] for t in tier_names]
    seg_names    = list(SEGMENTS.keys())
    seg_weights  = [SEGMENTS[s]["weight"] for s in seg_names]

    for i in range(N_CUSTOMERS):
        cid  = f"CUST{i+1:07d}"
        tier = random.choices(tier_names, tier_weights)[0]
        city = random.choice(CITIES[tier]["cities"])
        seg  = random.choices(seg_names, seg_weights)[0]

        age = random.randint(18, 70)
        # Inject ~2% impossible ages
        if random.random() < 0.02:
            age = random.choice([0, 15, 120])

        gender = random.choices(
            ["Male", "Female", "Other"],
            weights=[0.52, 0.46, 0.02]
        )[0]
        if random.random() < 0.03:
            gender = None

        # Monthly income varies by city tier
        income_mult = {"Metro": 2.5, "Tier1": 1.5, "Tier2": 1.0, "Tier3": 0.7}
        monthly_income = round(
            random.uniform(15000, 150000) * income_mult[tier], 2
        )
        if random.random() < 0.02:
            monthly_income = None

        join_date = rdate(date(2018, 1, 1), date(2023, 12, 31))

        records.append({
            "customer_id"   : cid,
            "age"           : age,
            "gender"        : gender,
            "city"          : city,
            "city_tier"     : tier,
            "monthly_income": monthly_income,
            "join_date"     : join_date.isoformat(),
            "true_segment"  : seg,   # ground truth — used ONLY for validation
            "phone"         : fake.phone_number()
                              if random.random() > 0.02 else None,
            "email"         : fake.email()
                              if random.random() > 0.05 else None,
        })

    df = pd.DataFrame(records)
    # Inject 0.5% duplicates
    dupes = df.sample(frac=0.005, random_state=SEED)
    df    = pd.concat([df, dupes], ignore_index=True)
    print(f"  -> {len(df):,} rows | {df.isnull().sum().sum():,} nulls")
    return df


# ================================================================
#  TABLE 3 — TRANSACTIONS  (streamed to SQLite)
# ================================================================

def generate_transactions(customers_df, products_df, conn):
    """
    Generate ~2 million transaction records based on each
    customer's true segment. The segment controls:
      - How often they buy (frequency)
      - How recently they last bought (recency)
      - How much they spend per order (monetary)

    Records are streamed to SQLite in batches of 50,000.
    Returns a summary DataFrame for the rfm_labels table.
    """
    print("Generating transactions (streaming to SQLite)...")

    conn.execute("DROP TABLE IF EXISTS transactions")
    conn.execute("""
        CREATE TABLE transactions (
            transaction_id  TEXT,
            customer_id     TEXT,
            product_id      TEXT,
            category        TEXT,
            transaction_date TEXT,
            quantity        INTEGER,
            unit_price      REAL,
            total_amount    REAL,
            payment_method  TEXT,
            is_returned     INTEGER
        )
    """)
    conn.commit()

    # Build product lookup for fast random selection
    prod_clean = products_df[
        (products_df["price"] > 0) &
        (products_df["price"] < 100000) &
        (products_df["is_active"] == 1)
    ].copy().reset_index(drop=True)

    customers_clean = customers_df.drop_duplicates(
        "customer_id"
    ).reset_index(drop=True)

    BATCH_SIZE   = 50_000
    batch        = []
    txn_num      = 0
    total_rows   = 0
    rfm_records  = []

    for _, cust in customers_clean.iterrows():
        cid = cust["customer_id"]
        seg = int(cust["true_segment"])
        s   = SEGMENTS[seg]

        # How many transactions in the history window (~2.5 years)
        annual_freq = random.randint(*s["freq_range"])
        n_txns      = max(1, int(annual_freq * 2.5
                                 + random.gauss(0, annual_freq * 0.3)))

        # Last purchase date determines recency
        days_since_last = random.randint(*s["recency_range"])
        last_purchase   = OBSERVATION_DATE - timedelta(days=days_since_last)
        last_purchase   = max(last_purchase, HISTORY_START)

        # Distribute transactions across the history window
        txn_dates = sorted([
            rdate(HISTORY_START, last_purchase)
            for _ in range(n_txns)
        ])

        total_spend = 0.0
        for txn_date in txn_dates:
            # Pick a random product
            prod = prod_clean.sample(1).iloc[0]

            avg_order = random.uniform(*s["avg_order_range"])
            qty       = random.choices(
                [1, 2, 3, 4, 5],
                weights=[0.55, 0.25, 0.12, 0.05, 0.03]
            )[0]

            unit_price   = round(avg_order / qty * random.uniform(0.7, 1.3), 2)
            unit_price   = max(1.0, unit_price)
            total_amount = round(unit_price * qty, 2)
            is_returned  = int(random.random() < 0.05)

            if is_returned:
                total_amount = -total_amount

            total_spend += max(0, total_amount)
            txn_num     += 1

            batch.append((
                f"TXN{txn_num:010d}",
                cid,
                prod["product_id"],
                prod["category"],
                txn_date.isoformat(),
                qty,
                unit_price,
                total_amount,
                random.choice(PAYMENT_METHODS),
                is_returned,
            ))

            if len(batch) >= BATCH_SIZE:
                conn.executemany(
                    "INSERT INTO transactions VALUES(?,?,?,?,?,?,?,?,?,?)",
                    batch
                )
                conn.commit()
                total_rows += len(batch)
                batch.clear()

        # Determine churn
        is_churned = int(random.random() < s["churn_rate"])

        rfm_records.append({
            "customer_id"   : cid,
            "true_segment"  : seg,
            "segment_name"  : s["name"],
            "recency_days"  : days_since_last,
            "frequency"     : n_txns,
            "monetary"      : round(total_spend, 2),
            "is_churned"    : is_churned,
            "last_purchase" : last_purchase.isoformat(),
        })

    if batch:
        conn.executemany(
            "INSERT INTO transactions VALUES(?,?,?,?,?,?,?,?,?,?)",
            batch
        )
        conn.commit()
        total_rows += len(batch)

    row_count = conn.execute(
        "SELECT COUNT(*) FROM transactions"
    ).fetchone()[0]
    print(f"  -> {row_count:,} transaction rows written to SQLite")
    return pd.DataFrame(rfm_records)


# ================================================================
#  MAIN
# ================================================================

def main():
    DB_PATH = os.environ.get("SEGMENTATION_DB_PATH") or os.path.join(
        os.path.dirname(__file__), "..", "data", "segmentation.db"
    )
    os.makedirs(
        os.path.dirname(os.path.abspath(DB_PATH)), exist_ok=True
    )

    print("=" * 65)
    print(" RealWorld-DS-ML | E-Commerce | Customer Segmentation")
    print(" Stage 1 : K-Means / DBSCAN clustering (unsupervised)")
    print(" Stage 2 : Cluster membership prediction (supervised)")
    print(" Stage 3 : Churn prediction per segment")
    print(" Concepts: RFM, K-Means, Silhouette, PCA, LIME,")
    print("           PDP, MLflow, Mutual Information")
    print("=" * 65)
    print(f" Customers   : {N_CUSTOMERS:,}")
    print(f" Products    : {N_PRODUCTS:,}")
    print(f" Target txns : ~2,000,000")
    print(f" Database    : {os.path.abspath(DB_PATH)}")
    print("=" * 65)

    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
        print("  Removed old database")

    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA cache_size=100000")

    try:
        products_df  = generate_products()
        customers_df = generate_customers()
        rfm_df       = generate_transactions(customers_df, products_df, conn)

        print("\nWriting tables to SQLite...")
        products_df.to_sql(
            "products", conn,
            if_exists="replace", index=False, chunksize=5000
        )
        print(f"  products     : {len(products_df):,} rows ✅")

        customers_df.to_sql(
            "customers", conn,
            if_exists="replace", index=False, chunksize=5000
        )
        print(f"  customers    : {len(customers_df):,} rows ✅")

        rfm_df.to_sql(
            "rfm_labels", conn,
            if_exists="replace", index=False, chunksize=5000
        )
        print(f"  rfm_labels   : {len(rfm_df):,} rows ✅")

        print("\nCreating indexes...")
        indexes = [
            "CREATE INDEX IF NOT EXISTS idx_cust_id  ON customers(customer_id)",
            "CREATE INDEX IF NOT EXISTS idx_prod_id  ON products(product_id)",
            "CREATE INDEX IF NOT EXISTS idx_txn_cid  ON transactions(customer_id)",
            "CREATE INDEX IF NOT EXISTS idx_txn_date ON transactions(transaction_date)",
            "CREATE INDEX IF NOT EXISTS idx_rfm_cid  ON rfm_labels(customer_id)",
        ]
        for sql in indexes:
            conn.execute(sql)
            tbl = sql.split("ON")[1].strip()
            print(f"  OK: {tbl}")
        conn.commit()

    finally:
        conn.close()

    # ── Summary ───────────────────────────────────────────────
    size_mb = os.path.getsize(DB_PATH) / 1024 / 1024
    print(f"\n{'='*65}")
    print(f" Database ready : {DB_PATH}")
    print(f" File size      : {size_mb:.1f} MB")
    print(f"{'='*65}")

    conn2 = sqlite3.connect(DB_PATH)
    for t in ["products", "customers", "transactions", "rfm_labels"]:
        n = conn2.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        print(f"  {t:<15}: {n:>10,} rows")

    print("\nSegment Distribution:")
    rows = conn2.execute("""
        SELECT
            true_segment,
            segment_name,
            COUNT(*)                              AS customers,
            ROUND(AVG(recency_days), 1)           AS avg_recency,
            ROUND(AVG(frequency), 1)              AS avg_frequency,
            ROUND(AVG(monetary), 0)               AS avg_monetary,
            ROUND(AVG(is_churned) * 100, 1)       AS churn_rate_pct
        FROM rfm_labels
        GROUP BY true_segment, segment_name
        ORDER BY true_segment
    """).fetchall()

    print(f"  {'Seg':<4} {'Name':<25} {'Customers':>10} "
          f"{'Recency':>8} {'Freq':>6} {'Monetary':>12} {'Churn%':>8}")
    print(f"  {'-'*77}")
    for r in rows:
        print(f"  {r[0]:<4} {r[1]:<25} {r[2]:>10,} "
              f"{r[3]:>8.1f} {r[4]:>6.1f} "
              f"INR {r[5]:>8,.0f} {r[6]:>7.1f}%")

    overall = conn2.execute("""
        SELECT COUNT(*), SUM(is_churned),
               ROUND(AVG(is_churned)*100, 2)
        FROM rfm_labels
    """).fetchone()
    print(f"\n  Overall: {overall[1]:,} churned / "
          f"{overall[0]:,} customers ({overall[2]}% churn rate)")

    print("\nTransaction Summary:")
    conn2.execute("""
        SELECT
            category,
            COUNT(*)                              AS txns,
            ROUND(AVG(total_amount), 0)           AS avg_amount,
            SUM(CASE WHEN is_returned=1 THEN 1 ELSE 0 END) AS returns
        FROM transactions
        WHERE total_amount > 0
        GROUP BY category
        ORDER BY txns DESC
    """).fetchall()
    rows2 = conn2.execute("""
        SELECT category,
               COUNT(*) as txns,
               ROUND(AVG(total_amount),0) as avg_amt,
               SUM(CASE WHEN is_returned=1 THEN 1 ELSE 0 END) as returns
        FROM transactions WHERE total_amount > 0
        GROUP BY category ORDER BY txns DESC
    """).fetchall()
    print(f"  {'Category':<18} {'Txns':>10} {'Avg (INR)':>12} {'Returns':>9}")
    print(f"  {'-'*53}")
    for r in rows2:
        print(f"  {r[0]:<18} {r[1]:>10,} INR {r[2]:>8,.0f} {r[3]:>9,}")

    conn2.close()
    print(f"\n{'='*65}")
    print(" Next step -> notebooks/01_database_setup.ipynb")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()