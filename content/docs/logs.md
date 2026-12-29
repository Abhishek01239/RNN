# Understanding execution logs

Each run shows a status, start time, duration and what started it.

| Status | Meaning |
| --- | --- |
| Pending | GitHub accepted the run and is waiting for a machine |
| Running | It is working now |
| Successful | It finished without an error |
| Failed | It stopped with an error. The reason is shown under the run. |
| Cancelled | You or GitHub stopped it |
| Unknown | GitHub reported a state we do not recognize. Open it on GitHub. |

Select **View log** to read what the automation printed. Logs come from GitHub when you ask and are not stored here. GitHub deletes them after its own retention period, normally 90 days.

## Files from a run

Some automations create files, such as a CSV. Select **Open on GitHub** and look under **Artifacts**. They are kept for 14 days.
