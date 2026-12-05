from pathlib import Path

import pandas as pd

RAW = Path("data/raw/KaggleV2-May-2016.csv")
OUT = Path("data/processed/appointments.parquet")


def main():
    df = pd.read_csv(RAW, parse_dates=["ScheduledDay", "AppointmentDay"])
    df = df.rename(columns={"No-show": "no_show", "Hipertension": "Hypertension",
                            "Handcap": "Handicap"})
    sched = df["ScheduledDay"].dt.tz_localize(None).dt.normalize()
    appt = df["AppointmentDay"].dt.tz_localize(None).dt.normalize()
    df["lead_days"] = (appt - sched).dt.days
    df["weekday"] = appt.dt.day_of_week.astype(str)
    df["appt_date"] = appt
    n0 = len(df)
    df = df[(df["Age"] >= 0) & (df["Age"] <= 110) & (df["lead_days"] >= 0)].copy()
    df["y"] = (df["no_show"] == "Yes").astype(int)
    df = df.sort_values("appt_date").reset_index(drop=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    print(f"{n0 - len(df)} lignes écartées, {len(df)} lignes écrites dans {OUT}")


if __name__ == "__main__":
    main()