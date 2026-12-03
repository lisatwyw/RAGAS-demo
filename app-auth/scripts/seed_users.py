import csv
import io
import os
from pathlib import Path
from dotenv import load_dotenv
from supabase import create_client

SCRIPT_DIR = Path(__file__).resolve().parent
load_dotenv(SCRIPT_DIR.parent / ".env")

supabase = create_client(
    os.environ["SUPABASE_URL"],
    os.environ["SUPABASE_SERVICE_ROLE_KEY"],
)

# Read CSV from GitHub Secret (USERS_CSV) if set, otherwise read local users.csv
csv_content = os.environ.get("USERS_CSV")
if csv_content:
    source = io.StringIO(csv_content.strip())
#else:
#    source = open(SCRIPT_DIR / "users.csv", newline="", encoding="utf-8")

existing_users = {
    u.email.lower(): u.id
    for u in supabase.auth.admin.list_users(per_page=1000)
}

with source as f:
    for row in csv.DictReader(f):
        email = row["email"].strip().lower()
        password = row["password"].strip()
        patient_ids = [p.strip() for p in row["patient_ids"].split(";") if p.strip()]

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

        if patient_ids:
            records = [{"user_id": user_id, "patient_id": pid} for pid in patient_ids]

            try:            
                supabase.table("care_team").upsert(
                    records,
                    on_conflict="user_id,patient_id",
                    ignore_duplicates=True,
                ).execute()
                print(f"            Assigned patients: {', '.join(patient_ids)}")
            except Exception as e:
                print( e )
