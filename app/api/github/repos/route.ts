import { route } from "@/lib/api";
import { githubFor } from "@/lib/github/connection";

interface Repo { full_name: string; private: boolean; archived: boolean; permissions?: { push?: boolean } }
export const GET = route("user", [60, 60], async ({ user }) => {
  const gh = await githubFor(user.id);
  const all: Repo[] = [];
  for (let page = 1; page <= 5; page++) { // the 500 most recently used
    const list = await gh.get<Repo[]>(`/user/repos?per_page=100&sort=pushed&affiliation=owner,collaborator,organization_member&page=${page}`);
    all.push(...list);
    if (list.length < 100) break;
  }
  return { repos: all.filter((r) => !r.archived && r.permissions?.push !== false).map((r) => ({ name: r.full_name, private: r.private })) };
});
