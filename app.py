import sqlite3
import numpy as np, pandas as pd, matplotlib.pyplot as plt, streamlit as st

st.set_page_config("Sales Employee Performance Analytics", layout="wide")
st.title("Sales Employee Performance Analytics and Management System")
CAT = ["Employee_Name", "Gender", "Department", "Region", "Sales_Channel", "Training_Level", "Access_to_Resources", "Motivation_Level"]
NUM = ["Experience_Years", "Working_Hours_Per_Day", "Calls_Made", "Leads_Generated", "Sales_Target", "Revenue_Generated", "Customer_Satisfaction", "Conversion_Rate"]

# MODULE 1: Load & clean (Pandas)
raw = pd.read_csv("sales_performance.csv") 
clean = raw.copy()
clean[NUM] = clean[NUM].fillna(clean[NUM].median())                 
for c in CAT: clean[c] = clean[c].fillna(clean[c].mode()[0])        

# MODULE 3: SQLite DB, table, insertion
con = sqlite3.connect("sales_performance.db", check_same_thread=False)
con.execute(f"CREATE TABLE IF NOT EXISTS employee (Employee_ID INTEGER PRIMARY KEY AUTOINCREMENT, "
            f"{', '.join(c + ' TEXT NOT NULL' for c in CAT)}, {', '.join(c + ' REAL' for c in NUM)})")
if con.execute("SELECT COUNT(*) FROM employee").fetchone()[0] == 0:
    clean[CAT + NUM].to_sql("employee", con, if_exists="append", index=False); con.commit()

def load():  
    d = pd.read_sql("SELECT * FROM employee", con)
    d["Sales_Efficiency_%"] = np.round(d.Revenue_Generated / d.Sales_Target * 100, 2)
    d["Performance_Category"] = np.select([d["Sales_Efficiency_%"] >= 100, d["Sales_Efficiency_%"] >= 75],
                                          ["Excellent", "Good"], "Needs Improvement")
    return d

def run(sql, params, msg):
    try: cur = con.execute(sql, params); con.commit(); st.success(msg.format(cur.lastrowid))
    except sqlite3.Error as e: st.error(f"Database error: {e}")

def bad(v):  
    return "Employee name is required." if not v["Employee_Name"].strip() else \
           "Sales_Target must be greater than 0." if v["Sales_Target"] <= 0 else None

def form(rec, key):
    opts = {c: sorted(clean[c].unique()) for c in CAT[1:]}
    with st.form(key):
        v = {"Employee_Name": st.text_input("Employee_Name", rec.get("Employee_Name", ""))}
        v |= {c: st.selectbox(c, opts[c], opts[c].index(rec[c]) if rec.get(c) in opts[c] else 0) for c in CAT[1:]}
        v |= {c: st.number_input(c, min_value=0.0, value=float(rec.get(c, 0.0))) for c in NUM}
        return v, st.form_submit_button("Submit")

t1, t2, t3 = st.tabs(["1. NumPy & Pandas", "2. Dashboard", "3. Database (CRUD)"])

# MODULE 3: CRUD + Search via GUI
with t3:
    op = st.radio("Operation", ["Create", "Read / Search by ID", "Update", "Delete"], horizontal=True)
    if op == "Create":
        v, ok = form({}, "add")
        if ok and bad(v): st.error(bad(v))
        elif ok: run(f"INSERT INTO employee ({','.join(v)}) VALUES ({','.join('?' * len(v))})", list(v.values()), "Employee added with ID {}.")
    else:
        eid = int(st.number_input("Employee ID", min_value=1, step=1))
        rec = pd.read_sql("SELECT * FROM employee WHERE Employee_ID=?", con, params=(eid,))
        if rec.empty: st.error(f"No employee found with ID {eid}.")
        elif op.startswith("Read"): st.success("Employee found."); st.dataframe(rec, hide_index=True)
        elif op == "Update":
            v, ok = form(rec.iloc[0].to_dict(), "upd")
            if ok and bad(v): st.error(bad(v))
            elif ok: run(f"UPDATE employee SET {','.join(c + '=?' for c in v)} WHERE Employee_ID=?", [*v.values(), eid], f"Employee {eid} updated.")
        else:
            st.dataframe(rec, hide_index=True)
            if st.button("Confirm Delete", type="primary"): run("DELETE FROM employee WHERE Employee_ID=?", (eid,), f"Employee {eid} deleted.")

df = load()
with t3: st.subheader(f"Updated Employee Records ({len(df)})"); st.dataframe(df, hide_index=True)

# MODULE 1: Exploration + NumPy analysis
with t1:
    a, b = st.columns(2)
    a.write(f"Raw dataset shape: {raw.shape}"); a.dataframe(raw.head())
    b.write("Missing values (before → after cleaning)")
    b.dataframe(pd.DataFrame({"Before": raw.isna().sum(), "After": clean.isna().sum()})[raw.isna().sum() > 0])
    st.write("Data types"); st.dataframe(raw.dtypes.astype(str).to_frame("dtype").T)
    st.write("Summary statistics (cleaned data)"); st.dataframe(clean.describe().round(2))
    st.subheader("Dataset with new columns: Sales_Efficiency_% and Performance_Category"); st.dataframe(df, hide_index=True)
    st.subheader("NumPy analysis: revenue, sales activity, target achievement")
    cols = ["Revenue_Generated", "Calls_Made", "Leads_Generated", "Sales_Efficiency_%"]
    arr = df[cols].to_numpy()
    st.dataframe(pd.DataFrame({"Mean": np.mean(arr, 0), "Median": np.median(arr, 0), "Std": np.std(arr, 0),
                               "Min": np.min(arr, 0), "Max": np.max(arr, 0), "75th pct": np.percentile(arr, 75, 0)}, index=cols).round(2))
    st.write(f"Total revenue: **{np.sum(arr[:, 0]):,.2f}** | Revenue per call: **{np.sum(arr[:, 0]) / np.sum(arr[:, 1]):,.2f}** | "
             f"Employees meeting target: **{np.sum(arr[:, 3] >= 100)} ({np.mean(arr[:, 3] >= 100) * 100:.1f}%)**")
    st.write("Factors influencing revenue (NumPy correlation with Revenue_Generated)")
    st.dataframe(pd.Series({c: np.corrcoef(df[c], df.Revenue_Generated)[0, 1] for c in NUM if c != "Revenue_Generated"},
                           name="Correlation").sort_values(ascending=False).round(3))

# MODULE 2: Dashboard
with t2:
    f = df.copy()
    st.sidebar.header("Filters")
    for c in ["Gender", "Department", "Region", "Motivation_Level"]:
        f = f[f[c].isin(st.sidebar.multiselect(c, sorted(df[c].unique()), default=sorted(df[c].unique())))]
    if f.empty: st.warning("No employees match the selected filters."); st.stop()
    m = st.columns(4)
    m[0].metric("Avg Revenue", f"{f.Revenue_Generated.mean():,.0f}"); m[1].metric("Avg Sales Target", f"{f.Sales_Target.mean():,.0f}")
    m[2].metric("Avg Working Hours", f"{f.Working_Hours_Per_Day.mean():.2f}")
    m[3].metric("% Achieving Target", f"{(f.Revenue_Generated >= f.Sales_Target).mean() * 100:.1f}%")
    fig, ax = plt.subplots(2, 2, figsize=(12, 9))
    g = f.groupby("Gender").Revenue_Generated.mean(); ax[0, 0].bar(g.index, g.values, color="steelblue")
    ax[0, 0].set(title="Average Revenue by Gender", ylabel="Revenue")
    p = f.Performance_Category.value_counts(); ax[0, 1].pie(p, labels=p.index, autopct="%1.1f%%"); ax[0, 1].set_title("Performance Categories")
    ax[1, 0].hist(f.Revenue_Generated, bins=15, color="seagreen", edgecolor="black")
    ax[1, 0].set(title="Revenue Distribution", xlabel="Revenue", ylabel="Employees")
    ax[1, 1].scatter(f.Leads_Generated, f.Revenue_Generated, alpha=0.7)
    ax[1, 1].set(title="Leads vs Revenue", xlabel="Leads Generated", ylabel="Revenue")
    plt.tight_layout(); st.pyplot(fig)
    st.subheader("Average Revenue by Training Level")
    st.dataframe(f.groupby("Training_Level").Revenue_Generated.agg(Avg_Revenue="mean", Employees="count").round(2))
    st.download_button("Download filtered records (CSV)", f.to_csv(index=False), "filtered_employees.csv", "text/csv")