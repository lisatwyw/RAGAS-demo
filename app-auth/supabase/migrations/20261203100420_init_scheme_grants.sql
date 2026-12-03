-- Run once in the Supabase SQL editor (project dashboard -> SQL). Synthetic-data demo schema.
-- Applications use the anon/publishable key only; these policies are what protect the data.

-- 1) Who may open which patient ------------------------------------------------------------------------
create table if not exists public.care_team (
  user_id    uuid not null references auth.users(id) on delete cascade,
  patient_id text not null,
  created_at timestamptz not null default now(),
  primary key (user_id, patient_id)
);
alter table public.care_team enable row level security;

drop policy if exists "read own assignments" on public.care_team;
create policy "read own assignments" on public.care_team
  for select to authenticated
  using (user_id = (select auth.uid()));
-- No insert/update/delete policies: assignments are managed by an admin in the dashboard, never by the app.

-- 2) Audit log (who touched which patient, and the decision) ---------------------------------------------
create table if not exists public.audit_log (
  id         bigint generated always as identity primary key,
  user_id    uuid not null default auth.uid(),
  patient_id text,
  action     text not null,
  decision   text not null,
  run_id     text,
  created_at timestamptz not null default now()
);
alter table public.audit_log enable row level security;

drop policy if exists "insert own audit rows" on public.audit_log;
create policy "insert own audit rows" on public.audit_log
  for insert to authenticated
  with check (user_id = (select auth.uid()));

drop policy if exists "read own audit rows" on public.audit_log;
create policy "read own audit rows" on public.audit_log
  for select to authenticated
  using (user_id = (select auth.uid()));
-- No update/delete policies: rows are append-only for app users. Admins read the full log in the dashboard.

-- 3) Usage events + atomic gate (per-user hourly and global daily caps, shared by all workers) -------------
create table if not exists public.usage_events (
  id         bigint generated always as identity primary key,
  user_id    uuid not null,
  created_at timestamptz not null default now()
);
create index if not exists usage_events_user_time_idx on public.usage_events (user_id, created_at desc);
create index if not exists usage_events_time_idx on public.usage_events (created_at desc);
alter table public.usage_events enable row level security;  -- no policies: only the function below touches it

create or replace function public.check_and_record_usage(per_user_hour int default 10, global_day int default 200)
returns text
language plpgsql
security definer
set search_path = public
as $$
declare
  uid uuid := auth.uid();
  user_cnt int;
  global_cnt int;
begin
  if uid is null then
    return 'unauthenticated';
  end if;
  perform pg_advisory_xact_lock(hashtext('usage_gate'));   -- serialise checks so concurrent users cannot overshoot
  select count(*) into user_cnt from public.usage_events
    where user_id = uid and created_at > now() - interval '1 hour';
  if user_cnt >= per_user_hour then
    return 'user_limit';
  end if;
  select count(*) into global_cnt from public.usage_events
    where created_at > now() - interval '1 day';
  if global_cnt >= global_day then
    return 'global_limit';
  end if;
  insert into public.usage_events (user_id) values (uid);
  return 'ok';
end;
$$;

revoke all on function public.check_and_record_usage(int, int) from public, anon;
grant execute on function public.check_and_record_usage(int, int) to authenticated;
 
-- App runtime role (`authenticated`)
grant usage on schema public to authenticated; -- Permit public to look up tables and functions
grant select on table public.care_team to authenticated; -- Permit select care_team for authenticated users
grant select, insert on table public.audit_log to authenticated; -- Permit insertion of entries into audit_log

-- Admin / seeding role (`service_role`)
grant usage on schema public to service_role; -- Permit admins to look up tables and functions
grant all on table public.care_team to service_role; -- Permit admins all privileges
grant all on table public.audit_log to service_role;
grant all on table public.usage_events to service_role;
