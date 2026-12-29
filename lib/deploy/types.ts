import type { FileMap } from "./files";

export type ExecutionStatus = "pending" | "running" | "successful" | "failed" | "cancelled" | "unknown";
export type StepState = "waiting" | "running" | "done" | "failed";
export interface Step { id: string; label: string; state: StepState; detail?: string }
export interface Run { id: string; attempt: number; trigger: string; status: ExecutionStatus; startedAt: string | null; finishedAt: string | null; url: string }
/** Saved with the automation. `created` steps let a failed deployment continue instead of starting over. */
export interface Location { repo: string; branch: string; dir: string; workflow: string; workflow_id?: number; repo_id?: number; private?: boolean }
export type RepoChoice = { mode: "existing"; repo: string } | { mode: "create"; name: string; private: boolean };

export interface DeployInput {
  slug: string; message: string; files: FileMap; keepFiles: string[]; workflow: string;
  secrets: Record<string, string>; staleSecrets: string[]; repo: RepoChoice; location: Partial<Location>;
  runNow: boolean; paused: boolean;
}
export interface DeployHooks { step(id: string, state: StepState, detail?: string): Promise<void>; located(location: Partial<Location>): Promise<void> }

/** One place where automations can run. Add a new environment by implementing this. */
export interface DeploymentProvider {
  id: string;
  steps: { id: string; label: string }[];
  deploy(input: DeployInput, hooks: DeployHooks): Promise<{ location: Location; commit: string | null }>;
  /** What the provider itself reports, or "missing" when the workflow is gone. */
  state(at: Location): Promise<{ state: "active" | "paused" | "missing"; detail?: string }>;
  run(at: Location): Promise<void>;
  setPaused(at: Location, paused: boolean): Promise<void>;
  retry(at: Location, runId: string): Promise<void>;
  cancel(at: Location, runId: string): Promise<void>;
  runs(at: Location): Promise<Run[]>;
  failure(at: Location, runId: string): Promise<string | null>;
  logs(at: Location, runId: string): Promise<{ text: string; url: string; truncated: boolean }>;
  remove(at: Location, secretNames: string[], message: string): Promise<void>;
}
