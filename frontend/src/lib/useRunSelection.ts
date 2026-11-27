import { useEffect, useMemo } from "react";
import { useSearchParams } from "react-router-dom";
import { api, type RunInfo, type SampleRow } from "./api";
import { useAsync } from "./util";

/** Shared run / model / sample selection persisted in the URL so every view is linkable and traceable. */
export function useRunSelection(opts: { needSample?: boolean } = {}) {
  const [params, setParams] = useSearchParams();
  const runs = useAsync(() => api.runs(), []);
  const runId = params.get("run") || runs.data?.[0]?.run_id || "";
  const run: RunInfo | undefined = runs.data?.find((r) => r.run_id === runId);
  const model = params.get("model") || run?.models?.[0] || "";
  const samples = useAsync<SampleRow[]>(() => (runId ? api.samples(runId) : Promise.resolve([])), [runId]);
  const modelSamples = useMemo(() => (samples.data || []).filter((s) => s.model === model), [samples.data, model]);
  const sampleId = params.get("sample") || (opts.needSample ? modelSamples[0]?.sample_id || "" : "");

  const set = (patch: Record<string, string | null>) => {
    const next = new URLSearchParams(params);
    for (const [k, v] of Object.entries(patch)) {
      if (v === null || v === "") next.delete(k);
      else next.set(k, v);
    }
    setParams(next, { replace: true });
  };

  useEffect(() => {
    if (!params.get("run") && runId) set({ run: runId });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [runId]);

  return {
    runs: runs.data || [],
    runsLoading: runs.loading,
    runsError: runs.error,
    runId,
    run,
    model,
    sampleId,
    samples: samples.data || [],
    modelSamples,
    sample: modelSamples.find((s) => s.sample_id === sampleId),
    setRun: (r: string) => set({ run: r, model: null, sample: null }),
    setModel: (m: string) => set({ model: m, sample: null }),
    setSample: (s: string) => set({ sample: s }),
    set,
  };
}
