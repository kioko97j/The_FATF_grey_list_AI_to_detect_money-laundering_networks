import { expect, test } from "vitest";
import { layout, mean, sd, toRows } from "./lib.js";

test("mean and sample standard deviation", () => { expect(mean([1, 2, 3])).toBe(2); expect(sd([1, 2, 3])).toBe(1); expect(sd([1])).toBeNull(); });
test("missing values are dropped, real zeros are kept", () => expect(toRows({ A: [{ f1: null }], B: [{ f1: 0 }] }, "f1").map((r) => r.name)).toEqual(["B"]));
test("money flows left to right, and a cycle places every account once", () => {
  const acc = ["s", "m", "e"].map((id) => ({ id })), tx = [["s", "m", "1"], ["m", "e", "2"], ["e", "s", "3"]].map(([from, to, time]) => ({ from, to, time }));
  const { pos } = layout(acc, tx, 600); expect(pos.size).toBe(3); expect(pos.get("s").x).toBeLessThan(pos.get("m").x); expect(pos.get("m").x).toBeLessThan(pos.get("e").x);
});
test("an account that funds another later is drawn to its left", () => {
  const acc = ["s", "m", "branch"].map((id) => ({ id })), tx = [["s", "m", "1"], ["branch", "s", "2"]].map(([from, to, time]) => ({ from, to, time }));
  const { pos } = layout(acc, tx, 600); expect(pos.get("branch").x).toBeLessThan(pos.get("s").x);
});
