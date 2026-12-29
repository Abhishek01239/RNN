/** There are no accounts in this edition. */
export const getViewer = async () => null;
export const userClient = async () => { throw new Error("no accounts"); };
export const listConnections = async () => [];
export const hasGitHub = () => false;
export const hasAccounts = () => false;
export const loginApps: Record<string, { kind: string }> = {};
export const loginReady = () => false;
export const formConnections = async () => ({ connections: {}, logins: {} });
