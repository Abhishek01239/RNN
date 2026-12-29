/** All branding lives here. Set the NEXT_PUBLIC_BRAND_* variables to rename the product. */
export const brand = {
  name: process.env.NEXT_PUBLIC_BRAND_NAME || "AutoFlow",
  tagline: process.env.NEXT_PUBLIC_BRAND_TAGLINE || "Automations that run on your own infrastructure",
};
/** Shown in the privacy policy and the terms. */
const email = process.env.NEXT_PUBLIC_CONTACT_EMAIL;
export const contact = email ? `write to [${email}](mailto:${email})` : "open an issue in [the project on GitHub](https://github.com/Abhishek01239/RNN/issues). Issues are public, so leave out personal details";
/** Safe for repository names, commit messages and user agents. */
export const brandSlug = brand.name.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") || "automations";
