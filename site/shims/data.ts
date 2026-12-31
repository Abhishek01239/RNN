import type { Template } from "../../lib/templates/schema";
export interface Data { templates: Template[]; shared: Record<string, string>; docker: Record<string, string>; assets: Record<string, Record<string, string>>; docs: Record<string, string>; featured: string[] }
export const data = {} as Data;
