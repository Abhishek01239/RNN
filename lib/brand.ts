/** All branding lives here. Set the NEXT_PUBLIC_BRAND_* variables to rename the product. */
export const brand = {
  name: process.env.NEXT_PUBLIC_BRAND_NAME || "AutoFlow",
  tagline: process.env.NEXT_PUBLIC_BRAND_TAGLINE || "Automations that run on your own infrastructure",
};
/** Safe for repository names, commit messages and user agents. */
export const brandSlug = brand.name.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") || "automations";
