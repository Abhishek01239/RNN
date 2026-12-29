-- Core schema. Row Level Security lives in the next migration.
create extension if not exists pgcrypto with schema extensions;

create type public.app_role as enum ('user', 'admin');
create type public.template_source as enum ('official', 'community');
create type public.publication_status as enum ('draft', 'published', 'unpublished');
create type public.submission_status as enum ('pending', 'approved', 'rejected');
create type public.automation_status as enum ('deploying', 'active', 'paused', 'failed', 'removed');
create type public.deployment_status as enum ('running', 'succeeded', 'failed');
create type public.execution_status as enum ('pending', 'running', 'successful', 'failed', 'cancelled', 'unknown');

create function public.touch_updated_at() returns trigger language plpgsql set search_path = '' as $$
begin new.updated_at = now(); return new; end $$;

create table public.profiles (
  id uuid primary key references auth.users (id) on delete cascade,
  display_name text check (char_length(display_name) between 1 and 80),
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create table public.user_roles (
  user_id uuid primary key references auth.users (id) on delete cascade,
  role public.app_role not null default 'user',
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create table public.automation_categories (
  id text primary key check (id ~ '^[a-z0-9]+(-[a-z0-9]+)*$'),
  parent_id text references public.automation_categories (id) on delete set null,
  name text not null check (char_length(name) between 2 and 60),
  description text not null default '',
  icon text not null default 'folder',
  position int not null default 100,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now(),
  check (parent_id is distinct from id)
);

create table public.automation_templates (
  id text primary key check (id ~ '^[a-z0-9]+(-[a-z0-9]+)*$'),
  source public.template_source not null default 'official',
  category_id text not null references public.automation_categories (id) on delete restrict,
  name text not null,
  summary text not null,
  status public.publication_status not null default 'draft',
  featured boolean not null default false,
  current_version text not null,
  author_id uuid references auth.users (id) on delete set null,
  author_name text,
  license text not null default 'MIT',
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);
create index automation_templates_listing on public.automation_templates (status, category_id, created_at desc);

create table public.template_versions (
  id uuid primary key default gen_random_uuid(),
  template_id text not null references public.automation_templates (id) on delete cascade,
  version text not null,
  metadata jsonb not null,
  schema jsonb not null,
  -- Source of community templates. Official ones ship with the app in /templates.
  files jsonb,
  notes text not null default '',
  created_at timestamptz not null default now(),
  unique (template_id, version)
);

create table public.template_integrations (
  template_id text not null references public.automation_templates (id) on delete cascade,
  integration_id text not null,
  required boolean not null default true,
  primary key (template_id, integration_id)
);
create index template_integrations_lookup on public.template_integrations (integration_id);

create table public.user_integrations (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references auth.users (id) on delete cascade,
  integration_id text not null,
  account_label text not null,
  scopes text[] not null default '{}',
  status text not null default 'connected' check (status in ('connected', 'error')),
  last_tested_at timestamptz,
  last_error text,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now(),
  unique (user_id, integration_id)
);

-- Encrypted by the app (AES-256-GCM) before it gets here. Only the server role can touch this table.
create table public.integration_credentials (
  user_integration_id uuid primary key references public.user_integrations (id) on delete cascade,
  ciphertext text not null check (ciphertext like 'v1.%'),
  updated_at timestamptz not null default now()
);

create table public.user_automations (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references auth.users (id) on delete cascade,
  template_id text not null references public.automation_templates (id) on delete restrict,
  template_version text not null,
  name text not null check (char_length(name) between 1 and 80),
  slug text not null check (slug ~ '^[a-z0-9-]{3,80}$'),
  target text not null check (target in ('github-actions')),
  status public.automation_status not null default 'deploying',
  status_detail text,
  -- Where it runs, for example {"repo":"me/automations","branch":"main","workflow_id":1}
  location jsonb not null default '{}',
  cron text,
  timezone text not null default 'UTC',
  last_synced_at timestamptz,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now(),
  unique (user_id, slug)
);
create index user_automations_owner on public.user_automations (user_id, created_at desc);
create index user_automations_template on public.user_automations (template_id);

-- Non-secret settings only. secret_keys lists which secrets exist in the user's repository, never their values.
create table public.automation_configurations (
  automation_id uuid primary key references public.user_automations (id) on delete cascade,
  values jsonb not null default '{}',
  secret_keys text[] not null default '{}',
  updated_at timestamptz not null default now()
);

create table public.deployment_records (
  id uuid primary key default gen_random_uuid(),
  automation_id uuid not null references public.user_automations (id) on delete cascade,
  user_id uuid not null references auth.users (id) on delete cascade,
  action text not null check (action in ('deploy', 'redeploy', 'remove')),
  status public.deployment_status not null default 'running',
  steps jsonb not null default '[]',
  commit_sha text,
  error text,
  error_code text,
  created_at timestamptz not null default now(),
  finished_at timestamptz
);
create index deployment_records_automation on public.deployment_records (automation_id, created_at desc);
create index deployment_records_owner on public.deployment_records (user_id);
create index deployment_records_errors on public.deployment_records (created_at desc) where status = 'failed';
-- One deployment at a time per automation
create unique index deployment_records_one_running on public.deployment_records (automation_id) where status = 'running';

create table public.execution_records (
  id uuid primary key default gen_random_uuid(),
  automation_id uuid not null references public.user_automations (id) on delete cascade,
  user_id uuid not null references auth.users (id) on delete cascade,
  provider_run_id text not null,
  attempt int not null default 1,
  trigger text,
  status public.execution_status not null default 'unknown',
  started_at timestamptz,
  finished_at timestamptz,
  url text,
  error text,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now(),
  unique (automation_id, provider_run_id)
);
create index execution_records_automation on public.execution_records (automation_id, started_at desc);
create index execution_records_owner on public.execution_records (user_id, started_at desc);

create table public.execution_events (
  id bigint generated always as identity primary key,
  execution_id uuid not null references public.execution_records (id) on delete cascade,
  user_id uuid not null references auth.users (id) on delete cascade,
  status public.execution_status not null,
  created_at timestamptz not null default now()
);
create index execution_events_execution on public.execution_events (execution_id, created_at);
create index execution_events_owner on public.execution_events (user_id);

create table public.community_submissions (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references auth.users (id) on delete cascade,
  template_id text not null,
  name text not null,
  author_name text not null,
  source_url text,
  metadata jsonb not null,
  schema jsonb not null,
  files jsonb not null,
  findings jsonb not null default '[]',
  status public.submission_status not null default 'pending',
  review_note text,
  reviewed_by uuid references auth.users (id) on delete set null,
  reviewed_at timestamptz,
  created_at timestamptz not null default now()
);
create index community_submissions_queue on public.community_submissions (status, created_at);
create index community_submissions_owner on public.community_submissions (user_id, created_at desc);

create table public.user_favorites (
  user_id uuid not null references auth.users (id) on delete cascade,
  template_id text not null references public.automation_templates (id) on delete cascade,
  created_at timestamptz not null default now(),
  primary key (user_id, template_id)
);
create index user_favorites_template on public.user_favorites (template_id);

create table public.user_ratings (
  user_id uuid not null references auth.users (id) on delete cascade,
  template_id text not null references public.automation_templates (id) on delete cascade,
  rating int not null check (rating between 1 and 5),
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now(),
  primary key (user_id, template_id)
);
create index user_ratings_template on public.user_ratings (template_id);

create table public.audit_logs (
  id bigint generated always as identity primary key,
  actor_id uuid references auth.users (id) on delete set null,
  action text not null,
  target text,
  details jsonb not null default '{}',
  created_at timestamptz not null default now()
);
create index audit_logs_recent on public.audit_logs (created_at desc);

create table public.rate_limits (
  key text primary key,
  hits int not null,
  resets_at timestamptz not null
);

do $$ declare t text; begin
  foreach t in array array['profiles','user_roles','automation_categories','automation_templates','user_integrations',
    'user_automations','execution_records','user_ratings'] loop
    execute format('create trigger touch before update on public.%I for each row execute function public.touch_updated_at()', t);
  end loop;
end $$;

insert into public.automation_categories (id, name, icon, position, description) values
  ('data-entry','Data Entry & Management','table',1,'Move and clean records without copy and paste.'),
  ('social-media','Social Media Automation','share',2,'Plan, publish and measure posts.'),
  ('youtube','YouTube Automation','youtube',3,'Upload and schedule videos.'),
  ('email','Email Automation','mail',4,'Sort, log and send email.'),
  ('web-automation','Web Automation','mouse',5,'Repeat steps on websites.'),
  ('web-scraping','Web Scraping','globe',6,'Collect public data from websites.'),
  ('ai','AI Automation','sparkles',7,'Summarize, label and understand text.'),
  ('business','Business Automation','briefcase',8,'Keep daily operations moving.'),
  ('marketing','Marketing Automation','megaphone',9,'Reach people at the right time.'),
  ('ecommerce','E-commerce Automation','cart',10,'Orders, stock and prices.'),
  ('finance','Finance & Reporting','chart',11,'Numbers, on time.'),
  ('developer','Developer Automation','code',12,'Less routine work around code.'),
  ('devops','DevOps Automation','activity',13,'Watch and maintain your services.'),
  ('file-management','File Management','file',14,'Convert, rename and organize files.'),
  ('database','Database Automation','database',15,'Copy, back up and sync data.'),
  ('productivity','Productivity Automation','check',16,'Small routines that save time.'),
  ('content-creation','Content Creation','pen',17,'Drafts and images from your ideas.'),
  ('customer-support','Customer Support','message',18,'Answer faster and miss nothing.'),
  ('research','Research Automation','search',19,'Follow a topic and its sources.'),
  ('personal','Personal Automation','user',20,'Reminders and routines for you.');

-- Closed until the next migration opens exactly what is needed
do $$ declare t record; begin
  for t in select tablename from pg_tables where schemaname = 'public' loop
    execute format('alter table public.%I enable row level security', t.tablename);
  end loop;
end $$;
