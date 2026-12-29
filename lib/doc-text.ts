import { contact } from "./brand";

/** Parts between these markers are about accounts. The edition without accounts leaves them out. */
export const cleanDoc = (text: string, brand: string, accounts = true) =>
  text.replace(/<!-- account -->\n([\s\S]*?)<!-- \/account -->\n/g, accounts ? "$1" : "").replaceAll("{{contact}}", contact).replaceAll("{{brand}}", brand);
