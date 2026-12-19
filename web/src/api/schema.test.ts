// @vitest-environment node
import { readFileSync } from "node:fs";

import openapiTS, { astToString } from "openapi-typescript";
import { expect, it } from "vitest";

const read = (name: string) =>
  readFileSync(new URL(`./${name}`, import.meta.url), "utf-8").replace(/\r\n/g, "\n");

it("the API types match the API description (run `npm run api-types` if not)", async () => {
  const generated = astToString(await openapiTS(read("openapi.json")));
  expect(read("schema.d.ts").endsWith(generated)).toBe(true);
});
