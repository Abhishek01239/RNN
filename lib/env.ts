import "server-only";
import { hkdfSync } from "node:crypto";

const read = (name: string) => process.env[name]?.trim() || "";

export const env = {
  /** On Vercel the production address is known, so APP_URL is needed only for another domain. */
  get appUrl() {
    const vercel = read("VERCEL_PROJECT_PRODUCTION_URL");
    return (read("APP_URL") || (vercel ? `https://${vercel}` : "http://localhost:3000")).replace(/\/+$/, "");
  },
  get supabaseUrl() { return read("NEXT_PUBLIC_SUPABASE_URL"); },
  get supabaseAnonKey() { return read("NEXT_PUBLIC_SUPABASE_ANON_KEY"); },
  get supabaseServiceKey() { return read("SUPABASE_SERVICE_ROLE_KEY"); },
  get githubClientId() { return read("GITHUB_CLIENT_ID"); },
  get githubClientSecret() { return read("GITHUB_CLIENT_SECRET"); },
  /** Without ENCRYPTION_KEY, one is derived from the server-only Supabase key, so there is one secret less to manage. */
  get encryptionKey() {
    const service = read("SUPABASE_SERVICE_ROLE_KEY");
    return read("ENCRYPTION_KEY") || (service ? Buffer.from(hkdfSync("sha256", service, "", "credential-encryption-v1", 32)).toString("base64") : "");
  },
  /** One free key for the stock videos of every deployed automation. */
  get pexelsKey() { return read("PEXELS_API_KEY"); },
  /** Overridden only by the tests, which run a stand-in for GitHub. */
  get githubApi() { return read("GITHUB_API_URL") || "https://api.github.com"; },
  get githubOidc() { return read("GITHUB_OIDC_URL") || "https://token.actions.githubusercontent.com"; },
  /** Tests only: a stand-in for every service that offers a login. */
  get connectTestUrl() { return read("CONNECT_TEST_URL"); },
  get githubWeb() { return read("GITHUB_WEB_URL") || "https://github.com"; },
};

export const hasAccounts = () => Boolean(env.supabaseUrl && env.supabaseAnonKey && env.supabaseServiceKey);
export const hasGitHub = () => Boolean(hasAccounts() && env.githubClientId && env.githubClientSecret && env.encryptionKey);
