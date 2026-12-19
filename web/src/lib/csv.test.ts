import { describe, expect, it } from "vitest";

import { boxScore } from "../test/fixtures";
import { boxScoreCsv } from "./csv";

describe("boxScoreCsv", () => {
  it("writes a header, every player and each team's totals", () => {
    const rows = boxScoreCsv(boxScore).trimEnd().split("\r\n");
    expect(rows).toHaveLength(1 + 2 + 2);
    expect(rows[0]?.startsWith("Team,Number,Player,Libero,Sets,Points")).toBe(true);
    expect(rows[1]).toBe(
      "Metalurg Pernik,7,Ivan Petrov,false,1 1 * - -,7,1,5,4,1,1,5,1,60,20,14,2,0,6,42.857142857142854,0",
    );
    // Commas and quotes in a name are escaped.
    expect(rows[2]).toContain('"Georgi, ""Gosho"""');
    expect(rows[3]?.startsWith("Pirin Razlog,,Team total")).toBe(true);
  });
});
