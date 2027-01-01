-- Closes the tables that anyone with the public key could read (found on 31 December 2026).
-- BEFORE running this: SUPABASE_KEY in backend/.env must be the secret (service_role) key, or the backend cannot
-- look up accounts any more. That key belongs only in backend/.env, never in the frontend.
-- Run it in Supabase: SQL Editor > New query. It changes who may read and write, not the data.
begin;

alter table public.profiles enable row level security;
alter table public.user_activity_logs enable row level security;
alter table public.raster_catalog enable row level security;

-- remove every earlier rule on these tables: one that is too open would keep them open
do $$
declare r record;
begin
  for r in select policyname, tablename from pg_policies
           where schemaname = 'public' and tablename in ('profiles', 'user_activity_logs', 'raster_catalog')
  loop
    execute format('drop policy %I on public.%I', r.policyname, r.tablename);
  end loop;
end $$;

revoke all on public.profiles, public.user_activity_logs, public.raster_catalog from anon, authenticated;
grant select, insert on public.profiles to authenticated;
grant insert on public.user_activity_logs to authenticated;

-- a user sees only their own profile, and may create it once, never as an admin; nobody can change a role from the browser
create policy "own profile: read" on public.profiles for select to authenticated using (auth.uid()::text = id::text);
create policy "own profile: create" on public.profiles for insert to authenticated
  with check (auth.uid()::text = id::text and role::text = 'NORMAL_USER' and not is_blocked);
-- the backend's login writes its own LOGIN entry as the user who just signed in; nobody can read the log from the browser
create policy "own login: record" on public.user_activity_logs for insert to authenticated
  with check (auth.uid()::text = user_id::text and action = 'LOGIN');

commit;

-- check: this must list exactly the three rules above
select tablename, policyname, cmd, roles from pg_policies
where schemaname = 'public' and tablename in ('profiles', 'user_activity_logs', 'raster_catalog');
-- check: who is an admin?
select email, role from public.profiles where role::text = 'ADMIN';
