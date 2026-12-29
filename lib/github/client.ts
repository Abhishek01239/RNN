import "server-only";
import { env } from "../env";
import { AppError } from "../errors";

/** GitHub REST calls with timeouts, retries where a repeat is safe, and messages a person can act on. */
export class GitHubError extends AppError {
  constructor(public ghStatus: number, message: string, code: string) { super(ghStatus === 404 ? 404 : 502, message, code); }
}

function explain(status: number, headers: Headers, message: string): GitHubError {
  if (status === 401) return new GitHubError(401, "GitHub no longer accepts this connection. Connect GitHub again on the Integrations page.", "github_auth");
  if (headers.get("x-ratelimit-remaining") === "0" || status === 429 || /rate limit/i.test(message))
    return new GitHubError(429, "GitHub's request limit is reached. Wait a few minutes and try again.", "github_rate_limit");
  if (status === 403) {
    const sso = headers.get("x-github-sso");
    return new GitHubError(403, sso ? "This organization uses single sign-on. Approve the app for it in your GitHub settings." : `GitHub refused this action: ${message}`, "github_forbidden");
  }
  if (status === 404) return new GitHubError(404, "GitHub cannot find this. It may be deleted, or the app may not have access to it.", "github_not_found");
  return new GitHubError(status, `GitHub answered with an error (${status}): ${message}`, `github_${status}`);
}

export class GitHub {
  constructor(private token: string) {}

  async raw(method: string, path: string, body?: unknown, attempt = 1): Promise<Response> {
    let res: Response;
    try {
      res = await fetch(env.githubApi + path, {
        method, body: body === undefined ? undefined : JSON.stringify(body), cache: "no-store", signal: AbortSignal.timeout(20_000),
        headers: { Authorization: `Bearer ${this.token}`, Accept: "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28",
          "User-Agent": "automation-marketplace", ...(body === undefined ? {} : { "Content-Type": "application/json" }) },
      });
    } catch {
      if (["GET", "PUT", "DELETE"].includes(method) && attempt < 3) { await sleep(attempt * 500); return this.raw(method, path, body, attempt + 1); }
      throw new GitHubError(502, "GitHub did not answer in time. Try again.", "github_unreachable");
    }
    if (res.status >= 500 && ["GET", "PUT", "DELETE"].includes(method) && attempt < 3) { await sleep(attempt * 500); return this.raw(method, path, body, attempt + 1); }
    if (!res.ok) {
      const data = await res.json().catch(() => ({})) as { message?: string; errors?: { message?: string }[] };
      throw explain(res.status, res.headers, [data.message, ...(data.errors ?? []).map((e) => e.message)].filter(Boolean).join(". ").slice(0, 300) || "no details");
    }
    return res;
  }
  async json<T>(method: string, path: string, body?: unknown): Promise<T> {
    const res = await this.raw(method, path, body);
    const text = await res.text();
    return (text ? JSON.parse(text) : null) as T;
  }
  get = <T>(path: string) => this.json<T>("GET", path);
}

export const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
export const isStatus = (e: unknown, status: number) => e instanceof GitHubError && e.ghStatus === status;
export const REPO = /^[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})\/[A-Za-z0-9._-]{1,100}$/;
