import { afterEach, describe, expect, it, vi } from "vitest";

afterEach(() => {
  vi.unstubAllGlobals();
  vi.unstubAllEnvs();
  vi.resetModules();
});

async function setup(accepted: boolean, base = "https://analysis.example/api") {
  vi.stubEnv("VITE_API_BASE", base);
  const confirm = vi.fn(() => accepted);
  vi.stubGlobal("window", { location: new URL("https://workbench.example/"), confirm });
  const fetch = vi.fn(async () => new Response("{}"));
  vi.stubGlobal("fetch", fetch);
  return { api: await import("@/lib/api"), confirm, fetch };
}

describe("server analysis disclosure", () => {
  it("keeps prompts in the tab when a visitor cancels", async () => {
    const { api, confirm, fetch } = await setup(false);
    await expect(api.getLogitLens("fictional input")).rejects.toBeInstanceOf(api.AnalysisCancelled);
    expect(confirm).toHaveBeenCalledOnce();
    expect(fetch).not.toHaveBeenCalled();
  });

  it("sends only the disclosed fields to the configured origin", async () => {
    const { api, confirm, fetch } = await setup(true, "/lab");
    await api.getGradients("fictional input", "Paris");
    expect(confirm.mock.calls.flat().join(" ")).toContain("https://workbench.example");
    expect(confirm.mock.calls.flat().join(" ")).toContain("Request fields: prompt, target_token.");
    expect(fetch).toHaveBeenCalledWith("https://workbench.example/lab/gradients", expect.objectContaining({
      method: "POST", body: JSON.stringify({ prompt: "fictional input", target_token: "Paris" }),
      redirect: "error",
    }));
    expect(confirm.mock.invocationCallOrder[0]).toBeLessThan(fetch.mock.invocationCallOrder[0]);
  });

  it("checks again for each send and leaves model loading prompt-free", async () => {
    const { api, confirm, fetch } = await setup(true);
    await api.loadModel("gpt2-small");
    expect(confirm).not.toHaveBeenCalled();
    await api.getLogitLens("first");
    confirm.mockReturnValue(false);
    await expect(api.getLogitLens("second")).rejects.toBeInstanceOf(api.AnalysisCancelled);
    expect(fetch).toHaveBeenCalledTimes(2);
  });
});
