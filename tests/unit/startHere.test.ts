/**
 * The example sentences on the first screen.
 *
 * Each is sent to /attention-heads, which refuses prompts over 64 tokens on
 * GPT-2 small. A word is at least one token, so this bounds them loosely; the
 * real check was a run against the live backend.
 */
import { describe, expect, it } from "vitest";
import { EXAMPLES } from "@/components/StartHere";

describe("first-screen examples", () => {
  it("are short enough for the every-head read and distinct", () => {
    for (const example of EXAMPLES) {
      expect(example.prompt.split(/\s+/).length).toBeLessThanOrEqual(40);
      expect(example.prompt).toBe(example.prompt.trim());
    }
    expect(new Set(EXAMPLES.map((e) => e.prompt)).size).toBe(EXAMPLES.length);
    expect(new Set(EXAMPLES.map((e) => e.label)).size).toBe(EXAMPLES.length);
  });

  it("opens on the sentence the page starts with", () => {
    expect(EXAMPLES[0].prompt).toBe("The Eiffel Tower is located in");
  });
});
