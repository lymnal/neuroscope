import { describe, expect, it } from "vitest";
import { describeErrorBody } from "@/lib/api";

describe("describeErrorBody", () => {
  it("returns the backend's reason instead of the JSON around it", () => {
    const body = JSON.stringify({
      detail:
        "prompt is 1300 tokens, which exceeds this model's 1024-token context window",
    });
    expect(describeErrorBody(body)).toBe(
      "prompt is 1300 tokens, which exceeds this model's 1024-token context window",
    );
  });

  it("names the field for request-shape errors", () => {
    const body = JSON.stringify({
      detail: [
        { loc: ["body", "layer"], msg: "Input should be less than or equal to 27" },
        { loc: ["body", "prompt"], msg: "Field required" },
      ],
    });
    expect(describeErrorBody(body)).toBe(
      "layer: Input should be less than or equal to 27; prompt: Field required",
    );
  });

  it("passes through anything that is not that shape", () => {
    expect(describeErrorBody("Internal Server Error")).toBe(
      "Internal Server Error",
    );
    expect(describeErrorBody('{"error":"nope"}')).toBe('{"error":"nope"}');
    expect(describeErrorBody('{"detail":{"code":7}}')).toBe(
      '{"detail":{"code":7}}',
    );
    expect(describeErrorBody('{"detail":[]}')).toBe('{"detail":[]}');
    expect(describeErrorBody("null")).toBe("null");
  });
});
