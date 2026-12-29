# Deploying to a VPS

You need a Linux server with [Docker](https://docs.docker.com/engine/install/ubuntu/). The smallest size of most providers is enough.

1. On an automation's deploy page, choose **Your own server**.
2. Fill in the settings and select **Download Docker folder**.
3. Copy the folder to your server:

   ```sh
   scp uptime-monitor-docker.zip you@your-server:
   ssh you@your-server
   unzip uptime-monitor-docker.zip && cd uptime-monitor
   ```

4. Add your secrets:

   ```sh
   cp .env.example .env
   chmod 600 .env
   nano .env
   ```

5. Start it:

   ```sh
   docker compose up -d --build
   ```

6. Read the log with `docker compose logs -f`.

The container runs without administrator rights and can write only to the automation's own folder. `INSTALL.md` in the folder also explains how to use cron without Docker.

<!-- account -->
This copy is separate from the website. Its status does not appear on your dashboard.
<!-- /account -->
