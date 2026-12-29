# Database

Migrations are in `supabase/migrations`. The first creates tables, the second security.

| Table | Purpose | Browser role may |
| --- | --- | --- |
| `profiles` | Display name | Read and rename own |
| `user_roles` | `user` or `admin` | Read own |
| `automation_categories` | Categories and subcategories | Read |
| `automation_templates` | Marketplace entries | Read published |
| `template_versions` | Metadata and schema per version, and code of community templates | Read published |
| `template_integrations` | Tools each template uses | Read published |
| `user_integrations` | Connection names and states | Read own |
| `integration_credentials` | Encrypted credentials | Nothing |
| `user_automations` | Deployed automations and where they are | Read own |
| `automation_configurations` | Settings without secrets, and names of stored secrets | Read own |
| `deployment_records` | Each deployment with its steps | Read own |
| `execution_records` | Runs reported by the provider | Read own |
| `execution_events` | Status changes of runs, written by a trigger | Read own |
| `community_submissions` | Submitted templates and reviews | Read own |
| `user_favorites` | Saved templates | Manage own |
| `user_ratings` | One rating per person | Manage own, after a run |
| `audit_logs` | Who did what | Nothing |
| `rate_limits` | Request counters | Nothing |

Deleting an account removes everything it owns. Audit entries stay without the person's ID, and approved community templates stay with the author name.

Functions: `is_admin()`, `template_stats()` for real public counts, and `hit_rate_limit()` for the server.
