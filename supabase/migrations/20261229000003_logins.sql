-- Accounts connected by login (OAuth) next to accounts connected with a pasted key
alter table public.user_integrations add column method text not null default 'key' check (method in ('key', 'login'));
update public.user_integrations set method = 'login' where integration_id = 'github';
-- Which of the owner's logins a deployed automation may ask a short-lived token for
alter table public.automation_configurations add column logins text[] not null default '{}';
