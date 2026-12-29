-- The parts of a Supabase project that our migrations rely on.
create schema extensions; create schema auth;
do $$ begin
  if not exists (select from pg_roles where rolname='anon') then create role anon nologin; create role authenticated nologin; create role service_role nologin bypassrls; end if;
end $$;
create table auth.users (id uuid primary key default gen_random_uuid(), email text unique not null, password text, raw_user_meta_data jsonb default '{}', created_at timestamptz default now());
create function auth.uid() returns uuid language sql stable as $$ select nullif(current_setting('request.jwt.claims', true)::jsonb ->> 'sub','')::uuid $$;
grant usage on schema public, auth to anon, authenticated, service_role;
-- Supabase grants these by default. The migrations must take them back.
alter default privileges in schema public grant all on tables to anon, authenticated, service_role;
alter default privileges in schema public grant execute on functions to anon, authenticated, service_role;
