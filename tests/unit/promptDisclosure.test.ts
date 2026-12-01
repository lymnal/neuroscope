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

  it("asks before reading attention, and names the one field it sends", async () => {
    const { api, confirm, fetch } = await setup(true);
    await api.getAttentionHeads("fictional input");
    expect(confirm).toHaveBeenCalledOnce();
    expect(confirm.mock.calls.flat().join(" ")).toContain("Request fields: prompt.");
    expect(fetch).toHaveBeenCalledWith("https://analysis.example/api/attention-heads", expect.objectContaining({
      method: "POST", body: JSON.stringify({ prompt: "fictional input" }), redirect: "error",
    }));
  });

  it("finds out what the backend can answer without sending anything of the visitor's", async () => {
    const { api, confirm, fetch } = await setup(true);
    fetch.mockResolvedValueOnce(new Response(JSON.stringify({ paths: { "/": {}, "/attention-heads": {} } })));
    await expect(api.getBackendRoutes()).resolves.toEqual(["/", "/attention-heads"]);
    expect(confirm).not.toHaveBeenCalled();
    expect(fetch).toHaveBeenCalledOnce();
    const [url, init] = fetch.mock.calls[0] as unknown as [string, RequestInit | undefined];
    expect(url).toBe("https://analysis.example/api/openapi.json");
    // A plain GET: no body, so no prompt.
    expect(init?.method).toBeUndefined();
    expect(init?.body).toBeUndefined();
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
