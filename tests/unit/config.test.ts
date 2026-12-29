import { describe, expect, it } from "vitest";
import { isVisible, safeFileName, validateConfig } from "@/lib/templates/config";
import { configSchema, requirementsOk, type Field } from "@/lib/templates/schema";

const f = (x: Partial<Field>): Field => ({ key: "k", type: "text", label: "L", ...x });
const run = (fields: Field[], values: object, secrets: object = {}, ctx = {}) => validateConfig(fields, { values: values as never, secrets: secrets as never }, ctx);

describe("configuration", () => {
  it.each([
    [f({ required: true }), "", "Enter a value"], [f({ type: "number", min: 5 }), 4, "Enter 5 or more"], [f({ type: "number" }), "abc", "Enter a number"],
    [f({ type: "number" }), "Infinity", "Enter a number"], [f({ type: "email" }), "nope", /email address/], [f({ type: "select", options: [{ value: "a", label: "A" }] }), "b", "Choose from the list"],
    [f({ type: "time" }), "25:00", "Choose a time"], [f({ type: "date" }), "x", "Choose a date"], [f({}), "a\nb", "Use one line"], [f({}), { a: 1 }, "Enter text"],
    [f({ type: "multiselect", options: [{ value: "a", label: "A" }] }), ["a", "z"], "Choose from the list"], [f({ pattern: "^https", pattern_help: "Start with https" }), "ftp", "Start with https"],
    [f({ type: "checkbox" }), "yes", "Choose on or off"], [f({ max_length: 3 }), "abcd", /at most 3/],
  ])("refuses bad input %#", (field, value, message) => { expect(run([field], { k: value }).errors.k).toMatch(message as string); });

  it("keeps types", () => { expect(run([f({ type: "number" }), f({ key: "b", type: "checkbox" })], { k: "5", b: true }).values).toEqual({ k: 5, b: true }); });
  it("refuses unknown settings", () => { expect(run([f({})], { k: "a", other: 1 }).errors.other).toBeTruthy(); });
  it("never lets a secret into the saved values", () => {
    const r = run([f({ type: "secret" })], { k: "hunter2" });
    expect(r.values).toEqual({}); expect(r.errors.k).toMatch(/separately/);
  });
  it("handles new, stored and saved secrets", () => {
    const s = [f({ type: "credentials", integration: "telegram", required: true })];
    expect(run(s, {}).errors.k).toBe("Enter a value");
    expect(run(s, {}, { k: { value: " x " } }).secrets.k).toEqual({ value: "x" });
    expect(run(s, {}, {}, { existingSecrets: ["k"] }).secrets.k).toEqual({ keep: true });
    expect(run(s, {}, { k: { keep: true } }).errors.k).toBeTruthy(); // cannot claim a secret that is not there
    expect(run(s, {}, { k: { saved: true } }).errors.k).toMatch(/not connected/);
    expect(run(s, {}, { k: { saved: true } }, { connected: ["telegram"] }).secrets.k).toEqual({ saved: true });
  });
  it("skips hidden settings, also through a hidden parent", () => {
    const fields = [f({ key: "a", type: "checkbox" }), f({ key: "b", type: "checkbox", show_if: { key: "a", equals: [true] } }), f({ key: "c", required: true, show_if: { key: "b", equals: [true] } })];
    expect(isVisible(fields[2]!, fields, { a: false, b: true })).toBe(false);
    expect(run(fields, { a: false, b: true }).errors).toEqual({});
    expect(run(fields, { a: true, b: true }).errors.c).toBe("Enter a value");
  });
  it("cleans and checks files", () => {
    const file = [f({ type: "file", accept: ".csv" })];
    expect(run(file, { k: { name: "../../a b.csv", data: "YQ==" } }).values.k).toBe("files/a-b.csv");
    expect(run(file, { k: { name: "a.exe", data: "YQ==" } }).errors.k).toMatch(/\.csv/);
    expect(run(file, { k: { name: "a.csv", data: "A".repeat(1_400_000) } }).errors.k).toMatch(/1 MB/);
    expect(run(file, { k: { name: "a.csv" } }).errors.k).toBeTruthy();
    expect(run(file, { k: { name: "a.csv" } }, {}, { existingFiles: { k: "files/a.csv" } }).errors).toEqual({});
    expect(safeFileName("...")).toBe("file");
  });
});

describe("template rules", () => {
  it("refuses broken schemas", () => {
    for (const fields of [[f({}), f({})], [f({ type: "select" })], [f({ show_if: { key: "zz", equals: ["a"] } })], [f({ type: "secret", default: "x" })], [f({ pattern: "(a+)+$" })], [f({ pattern: "(" })]])
      expect(configSchema.safeParse({ fields }).success).toBe(false);
  });
  it("allows only exact PyPI requirements", () => {
    expect(requirementsOk("requests==2.34.2\npsycopg[binary]==3.3.11\n# note")).toBe(true);
    for (const bad of ["requests", "requests>=2", "git+https://x/y", "-r other.txt", "--index-url https://x", "a==1 --hash=x", "./local"]) expect(requirementsOk(bad)).toBe(false);
  });
});
