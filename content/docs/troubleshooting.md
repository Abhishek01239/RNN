# Troubleshooting

## The deployment stops at "Confirm that GitHub sees the workflow"

Open the repository's **Settings**, then **Actions**, then **General**, and allow actions. Deploy again.

## "The branch is protected"

The repository does not allow direct commits. Use another repository, or let us create one.

## "GitHub no longer accepts this connection"

You or your organization withdrew the access. [Connect GitHub again](/integrations).

## A run fails

Read the line under the run. It names the setting or service that caused the problem. Each automation's page also has its own troubleshooting list.

## "Remember progress" fails in the log

The workflow may not write to the repository. In **Settings**, **Actions**, **General**, choose **Read and write permissions**. In an organization, an owner may have to allow this.

## A scheduled run is late or missing

GitHub delays and sometimes skips scheduled runs when it is busy. Check that the automation is Active and that you have Actions minutes left.

## The status here differs from GitHub

Select **Refresh**. If GitHub cannot be reached, you see the last known state and a warning.
