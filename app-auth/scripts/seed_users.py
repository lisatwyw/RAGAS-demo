
import csv
import os
from supabase import create_client

SUPABASE_URL = os.environ["SUPABASE_URL"]
SERVICE_ROLE_KEY = os.environ["SUPABASE_SERVICE_ROLE_KEY"]

supabase = create_client(SUPABASE_URL, SERVICE_ROLE_KEY)

# Pre-fetch existing users so the script is safe to re-run
existing_users = {
    u.email.lower(): u.id
    for u in supabase.auth.admin.list_users(per_page=1000)
}

with open("users.csv", newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        email = row["email"].strip().lower()
        password = row["password"].strip()
        patient_ids = [p.strip() for p in row["patient_ids"].split(";") if p.strip()]

        # 1. Create user if they don't exist yet
        if email in existing_users:
            user_id = existing_users[email]
            print(f"[SKIP AUTH] {email} already exists ({user_id})")
        else:
            res = supabase.auth.admin.create_user({
                "email": email,
                "password": password,
                "email_confirm": True,
            })
            user_id = res.user.id
            print(f"[CREATED]   {email} -> {user_id}")

        # 2. Upsert care_team assignments
        if patient_ids:
            records = [{"user_id": user_id, "patient_id": pid} for pid in patient_ids]
            supabase.table("care_team").upsert(
                records,
                on_conflict="user_id,patient_id",
                ignore_duplicates=True,
            ).execute()
            print(f"            Assigned patients: {', '.join(patient_ids)}")
