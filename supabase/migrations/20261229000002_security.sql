-- Row Level Security, privileges and server-side functions.
-- Rule: the browser role can read its own rows and write only what is harmless.
-- Everything about credentials, deployments, runs and roles is written by the server role.

create function public.is_admin() returns boolean language sql stable security definer set search_path = '' as $$
  select exists (select 1 from public.user_roles where user_id = (select auth.uid()) and role = 'admin')
$$;

create function public.handle_new_user() returns trigger language plpgsql security definer set search_path = '' as $$
begin
  insert into public.profiles (id, display_name)
    values (new.id, nullif(left(trim(coalesce(new.raw_user_meta_data ->> 'display_name', '')), 80), ''));
  insert into public.user_roles (user_id) values (new.id);
  return new;
end $$;
create trigger on_auth_user_created after insert on auth.users for each row execute function public.handle_new_user();

-- Start from nothing: Supabase grants broad table privileges by default.
revoke all on all tables in schema public from anon, authenticated;
alter default privileges in schema public revoke all on tables from anon, authenticated;

do $$ declare t record; begin
  for t in select tablename from pg_tables where schemaname = 'public' loop
    execute format('alter table public.%I enable row level security', t.tablename);
  end loop;
end $$;

-- Marketplace
grant select on public.automation_categories, public.automation_templates, public.template_versions, public.template_integrations to anon, authenticated;
create policy "anyone reads categories" on public.automation_categories for select using (true);
create policy "anyone reads published templates" on public.automation_templates for select using (status = 'published');
create policy "admins read all templates" on public.automation_templates for select to authenticated using ((select public.is_admin()));
create policy "versions follow their template" on public.template_versions for select
  using (exists (select 1 from public.automation_templates t where t.id = template_id));
create policy "integrations follow their template" on public.template_integrations for select
  using (exists (select 1 from public.automation_templates t where t.id = template_id));

-- Own account
grant select on public.profiles, public.user_roles to authenticated;
grant update (display_name) on public.profiles to authenticated;
create policy "read own profile" on public.profiles for select to authenticated using (id = (select auth.uid()));
create policy "update own profile" on public.profiles for update to authenticated using (id = (select auth.uid())) with check (id = (select auth.uid()));
create policy "read own role" on public.user_roles for select to authenticated using (user_id = (select auth.uid()));

-- Own automations: read only
grant select on public.user_integrations, public.user_automations, public.automation_configurations,
  public.deployment_records, public.execution_records, public.execution_events, public.community_submissions to authenticated;
create policy "read own" on public.user_integrations for select to authenticated using (user_id = (select auth.uid()));
create policy "read own" on public.user_automations for select to authenticated using (user_id = (select auth.uid()));
create policy "read own" on public.automation_configurations for select to authenticated
  using (exists (select 1 from public.user_automations a where a.id = automation_id and a.user_id = (select auth.uid())));
create policy "read own" on public.deployment_records for select to authenticated using (user_id = (select auth.uid()));
create policy "read own" on public.execution_records for select to authenticated using (user_id = (select auth.uid()));
create policy "read own" on public.execution_events for select to authenticated using (user_id = (select auth.uid()));
create policy "read own" on public.community_submissions for select to authenticated using (user_id = (select auth.uid()));

-- Favorites and ratings
grant select, insert, delete on public.user_favorites to authenticated;
create policy "own favorites" on public.user_favorites for all to authenticated
  using (user_id = (select auth.uid())) with check (user_id = (select auth.uid()));
grant select, insert, delete on public.user_ratings to authenticated;
grant update (rating) on public.user_ratings to authenticated;
create policy "read own ratings" on public.user_ratings for select to authenticated using (user_id = (select auth.uid()));
create policy "delete own ratings" on public.user_ratings for delete to authenticated using (user_id = (select auth.uid()));
create policy "change own ratings" on public.user_ratings for update to authenticated using (user_id = (select auth.uid())) with check (user_id = (select auth.uid()));
-- Only people whose copy has really run can rate a template
create policy "rate what you ran" on public.user_ratings for insert to authenticated with check (
  user_id = (select auth.uid()) and exists (
    select 1 from public.user_automations a join public.execution_records e on e.automation_id = a.id
    where a.user_id = (select auth.uid()) and a.template_id = user_ratings.template_id));

-- integration_credentials, audit_logs and rate_limits have no policy: only the server role reaches them.

-- Real counts for the marketplace, without showing who did what
create function public.template_stats() returns table (template_id text, deployments bigint, favorites bigint, rating numeric, ratings bigint)
language sql stable security definer set search_path = '' as $$
  select t.id,
    (select count(*) from public.user_automations a where a.template_id = t.id and a.status in ('active', 'paused')),
    (select count(*) from public.user_favorites f where f.template_id = t.id),
    (select round(avg(r.rating), 1) from public.user_ratings r where r.template_id = t.id),
    (select count(*) from public.user_ratings r where r.template_id = t.id)
  from public.automation_templates t where t.status = 'published'
$$;

create function public.hit_rate_limit(p_key text, p_limit int, p_seconds int) returns boolean
language plpgsql security definer set search_path = '' as $$
declare allowed boolean;
begin
  insert into public.rate_limits as r (key, hits, resets_at) values (p_key, 1, now() + make_interval(secs => p_seconds))
  on conflict (key) do update set
    hits = case when r.resets_at <= now() then 1 else r.hits + 1 end,
    resets_at = case when r.resets_at <= now() then excluded.resets_at else r.resets_at end
  returning hits <= p_limit into allowed;
  delete from public.rate_limits where resets_at < now() - interval '1 day';
  return allowed;
end $$;

-- Every status change of a run becomes an event
create function public.log_execution_event() returns trigger language plpgsql security definer set search_path = '' as $$
begin
  if tg_op = 'INSERT' or new.status is distinct from old.status then
    insert into public.execution_events (execution_id, user_id, status) values (new.id, new.user_id, new.status);
  end if;
  return new;
end $$;
create trigger log_event after insert or update on public.execution_records for each row execute function public.log_execution_event();

revoke execute on all functions in schema public from public, anon, authenticated;
grant execute on function public.is_admin() to authenticated;
grant execute on function public.template_stats() to anon, authenticated;
grant all on all tables in schema public to service_role;
grant usage, select on all sequences in schema public to service_role;
grant execute on all functions in schema public to service_role;
