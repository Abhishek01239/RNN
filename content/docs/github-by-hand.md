# Adding files to GitHub yourself

Use this when you download the **GitHub folder** from an automation's setup page. Do it on a computer, because phones cannot upload folders to GitHub.

1. Unpack the ZIP. It contains `automations`, `.github` and `SETUP.md`. On a Mac, press Cmd+Shift+. to see `.github`. On Linux, press Ctrl+H.
2. Create a [new repository](https://github.com/new). Choose **Private** and select **Add a README file**.
3. In the repository, select **Add file**, then **Upload files**. Drag in the `automations` and `.github` folders and commit.
4. If the automation needs keys, open **Settings**, **Secrets and variables**, **Actions**. Add each name listed in `SETUP.md` with your value.
5. Open **Actions**, choose the automation and select **Run workflow**.

After that, GitHub follows the schedule. To see what happened, open **Actions** and select a run.

## Changing it later

Edit `automations/<name>/config.json` on GitHub, or fill in the form again and upload the new files over the old ones.

## Stopping it

In **Actions**, choose the automation, open the menu with three dots and select **Disable workflow**.

## If it does not start

- The workflow is missing: check that `.github/workflows` was uploaded.
- "Remember progress" fails: in **Settings**, **Actions**, **General**, choose **Read and write permissions**.
- A secret is not set: compare the names with `SETUP.md`. They must match exactly.
