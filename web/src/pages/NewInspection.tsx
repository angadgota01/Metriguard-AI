import { useEffect, useRef, useState, type DragEvent } from "react";
import { useNavigate } from "react-router-dom";
import { useMutation, useQuery } from "@tanstack/react-query";
import {
  Camera, Check, ImagePlus, Layers, Loader2, Trash2, Upload,
} from "lucide-react";
import { get, post } from "../lib/api";
import { useAuth } from "../lib/auth";
import type { Meta, Scenario } from "../lib/types";
import {
  Alert, Button, Card, CardHeader, Empty, Field, PageHeader, Segmented, Spinner, cx,
} from "../components/ui";
import { Badge } from "../components/status";

const CATEGORIES = [
  { key: "FRONT", label: "Front panel" },
  { key: "BACK", label: "Back panel" },
  { key: "SIDE", label: "Side panel" },
  { key: "TOP", label: "Top" },
  { key: "BOTTOM", label: "Bottom" },
  { key: "MRP_CLOSEUP", label: "MRP / label close-up" },
  { key: "ECOMMERCE_LISTING", label: "E-commerce listing" },
  { key: "OTHER", label: "Other" },
];

const STAGES = [
  "Image validation and preprocessing",
  "Optical character recognition",
  "Domain OCR repair",
  "Declaration extraction",
  "Applicability and rule evaluation",
  "Scoring and evidence capture",
];

const CAL_DEFAULT = {
  enabled: false, shape: "RECTANGULAR", package_width_mm: 100, width_cm: 10, height_cm: 15,
  diameter_cm: 7, total_surface_sqcm: 300, is_moulded: false,
};
type Cal = typeof CAL_DEFAULT;

interface Staged {
  id: string;
  file: File;
  url: string;
  category: string;
  source: string;
}

type Source = "upload" | "camera" | "demo";

let seq = 0;
const stageFile = (file: File, category: string, source: string): Staged => ({
  id: `s${++seq}`, file, url: URL.createObjectURL(file), category, source,
});

async function fetchAsFile(url: string, filename: string): Promise<File> {
  const res = await fetch(url, { credentials: "same-origin" });
  if (!res.ok) throw new Error(`Could not load ${filename}`);
  const blob = await res.blob();
  return new File([blob], filename, { type: blob.type });
}

export default function NewInspection() {
  const navigate = useNavigate();
  const { can } = useAuth();
  const meta = useQuery({ queryKey: ["meta"], queryFn: () => get<Meta>("/meta") });

  const [source, setSource] = useState<Source>("upload");
  const [staged, setStaged] = useState<Staged[]>([]);
  const [scenario, setScenario] = useState<Scenario | null>(null);
  const [location, setLocation] = useState("");
  const [remarks, setRemarks] = useState("");
  const [engine, setEngine] = useState<string>("");
  const useLlm = false;
  const [cal, setCal] = useState<Cal>(CAL_DEFAULT);
  const [stage, setStage] = useState(0);
  const [loadError, setLoadError] = useState("");

  useEffect(() => {
    if (meta.data && !engine) setEngine(meta.data.default_engine);
  }, [meta.data, engine]);

  useEffect(() => () => staged.forEach((s) => URL.revokeObjectURL(s.url)), []); // eslint-disable-line react-hooks/exhaustive-deps

  const add = (items: Staged[], replace = false) =>
    setStaged((prev) => {
      if (replace) prev.forEach((s) => URL.revokeObjectURL(s.url));
      return [...(replace ? [] : prev), ...items].slice(0, 8);
    });

  const run = useMutation({
    mutationFn: async () => {
      const fd = new FormData();
      staged.forEach((s) => {
        fd.append("files", s.file, s.file.name);
        fd.append("categories", s.category);
      });
      fd.append("location", location);
      fd.append("remarks", remarks);
      fd.append("engine", engine);
      fd.append("use_llm", String(useLlm));
      fd.append("calibration", JSON.stringify(cal));
      if (scenario) fd.append("demo_scenario", scenario.key);
      return post<{ id: number; reference: string }>("/inspections/analyze", fd);
    },
    onSuccess: (r) => navigate(`/inspections/${r.id}`, { state: { justCreated: true } }),
  });

  // Advance the stage indicator while the single analysis request runs.
  useEffect(() => {
    if (!run.isPending) return;
    setStage(0);
    const t = setInterval(() => setStage((s) => Math.min(STAGES.length - 1, s + 1)), 1500);
    return () => clearInterval(t);
  }, [run.isPending, engine]);

  const hasFront = staged.some((s) => s.category === "FRONT");

  if (!can("inspection.create")) {
    return <Alert tone="warning" title="Not permitted">Your role does not include creating inspections.</Alert>;
  }

  return (
    <>
      <PageHeader
        title="New inspection"
        description="Add photographs of the package and run the analysis."
      />

      <div className="grid gap-6 xl:grid-cols-[1fr_380px]">
        <div className="space-y-6">
          <Card>
            <CardHeader
              title="Photographs"
              description="Up to 8 images: front, back and any side carrying declarations."
              actions={<Segmented<Source> value={source} onChange={setSource} options={[
                { key: "upload", label: "Upload" }, { key: "camera", label: "Camera" },
                { key: "demo", label: "Demo" },
              ]} />}
            />
            {loadError && <Alert tone="error" className="mb-4">{loadError}</Alert>}
            {source === "upload" && <UploadZone onFiles={(files) => add(files.map((f) => stageFile(f, staged.length === 0 ? "FRONT" : "BACK", "upload")))} />}
            {source === "camera" && <CameraCapture onFile={(f) => add([stageFile(f, staged.length === 0 ? "FRONT" : "BACK", "camera")])} />}
            {source === "demo" && (
              <ScenarioPicker
                active={scenario?.key}
                onLoad={async (s) => {
                  setLoadError("");
                  try {
                    const files = await Promise.all(s.images.map((im) =>
                      fetchAsFile(`/api/demo/scenarios/${s.key}/images/${im.index}`, im.filename)));
                    add(files.map((f, i) => stageFile(f, s.images[i].category, "demo")), true);
                    setScenario(s);
                    if (s.calibration) setCal({ ...CAL_DEFAULT, ...(s.calibration as Partial<Cal>), enabled: true });
                  } catch (e) {
                    setLoadError(e instanceof Error ? e.message : String(e));
                  }
                }}
              />
            )}
          </Card>

          <Card>
            <CardHeader
              title={`Staged photographs (${staged.length})`}
              description="Set the panel each photograph shows."
              actions={staged.length > 0 && (
                <Button size="sm" variant="ghost" icon={Trash2} onClick={() => { add([], true); setScenario(null); }}>Clear all</Button>
              )}
            />
            {staged.length === 0 ? (
              <Empty icon={ImagePlus} title="No photographs staged" description="Upload or capture photographs, or load a demo scenario." />
            ) : (
              <>
                {!hasFront && (
                  <Alert tone="warning" className="mb-4">
                    No photograph is marked as the front panel. The placement check under Rule 8(1) will be referred for field verification.
                  </Alert>
                )}
                <ul className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
                  {staged.map((s) => (
                    <li key={s.id} className="overflow-hidden rounded-lg border border-slate-200 bg-white">
                      <div className="aspect-[4/3] bg-slate-100">
                        <img src={s.url} alt={s.file.name} className="h-full w-full object-contain" />
                      </div>
                      <div className="space-y-2 p-3">
                        <div className="flex items-center justify-between gap-2">
                          <span className="truncate text-[12.5px] font-medium text-slate-800" title={s.file.name}>{s.file.name}</span>
                          <button className="rounded p-1 text-slate-400 hover:bg-slate-100 hover:text-red-600" aria-label="Remove"
                            onClick={() => setStaged((p) => p.filter((x) => x.id !== s.id))}>
                            <Trash2 className="size-3.5" />
                          </button>
                        </div>
                        <select className="input !py-1.5 text-[12.5px]" value={s.category}
                          onChange={(e) => setStaged((p) => p.map((x) => (x.id === s.id ? { ...x, category: e.target.value } : x)))}>
                          {CATEGORIES.map((c) => <option key={c.key} value={c.key}>{c.label}</option>)}
                        </select>
                      </div>
                    </li>
                  ))}
                </ul>
              </>
            )}
          </Card>
        </div>

        <div className="space-y-6">
          <Card>
            <CardHeader title="Details" />
            <div className="space-y-4">
              <Field label="Location / premises">
                <input className="input" value={location} onChange={(e) => setLocation(e.target.value)} placeholder="e.g. Metro Retail, Koramangala, Bengaluru" />
              </Field>
              <Field label="Officer's remarks">
                <textarea className="input min-h-20" value={remarks} onChange={(e) => setRemarks(e.target.value)} placeholder="Optional notes for the report" />
              </Field>
            </div>
          </Card>

          {meta.data && meta.data.engines.length > 1 && (
            <Card>
              <Field label="Reading engine">
                <select className="input" value={engine} onChange={(e) => setEngine(e.target.value)}>
                  {meta.data.engines.map((e) => (
                    <option key={e.key} value={e.key}>
                      {e.key === "gemini" ? (e.label.includes("Groq") ? "Gemini, with Groq fallback" : "Gemini") : "Groq"}
                    </option>
                  ))}
                </select>
              </Field>
            </Card>
          )}

          <Card>
            {run.isPending ? (
              <div>
                <div className="mb-3 text-[13.5px] font-semibold">Analysing {staged.length} photograph(s)</div>
                <ol className="space-y-2">
                  {STAGES.map((label, i) => (
                    <li key={label} className="flex items-center gap-2.5 text-[13px]">
                      {i < stage ? <Check className="size-4 text-green-600" />
                        : i === stage ? <Loader2 className="size-4 animate-spin text-brand-600" />
                          : <span className="mx-1 size-2 rounded-full bg-slate-300" />}
                      <span className={i <= stage ? "text-slate-800" : "text-slate-400"}>{label}</span>
                    </li>
                  ))}
                </ol>
              </div>
            ) : (
              <>
                {run.error && <Alert tone="error" className="mb-4">{(run.error as Error).message}</Alert>}
                {meta.data && meta.data.engines.length === 0 && (
                  <Alert tone="warning" className="mb-4" title="No online model configured">
                    Add GEMINI_API_KEY or GROQ_API_KEY to the .env file and restart the server.
                  </Alert>
                )}
                <Button variant="primary" className="w-full" icon={Layers} disabled={!staged.length || meta.data?.engines.length === 0} onClick={() => run.mutate()}>
                  Run analysis
                </Button>
                <p className="mt-2 text-center text-[12px] text-slate-500">
                  {scenario ? `Demo scenario: ${scenario.title}` : "The inspection is recorded under your name."}
                </p>
              </>
            )}
          </Card>
        </div>
      </div>
    </>
  );
}

function UploadZone({ onFiles }: { onFiles: (files: File[]) => void }) {
  const ref = useRef<HTMLInputElement>(null);
  const [over, setOver] = useState(false);
  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    setOver(false);
    onFiles(Array.from(e.dataTransfer.files).filter((f) => f.type.startsWith("image/")));
  };
  return (
    <div
      onDragOver={(e) => { e.preventDefault(); setOver(true); }}
      onDragLeave={() => setOver(false)}
      onDrop={onDrop}
      onClick={() => ref.current?.click()}
      className={cx(
        "flex cursor-pointer flex-col items-center justify-center rounded-lg border-2 border-dashed px-6 py-10 text-center transition-colors",
        over ? "border-brand-500 bg-brand-50" : "border-slate-300 hover:border-slate-400 hover:bg-slate-50",
      )}
    >
      <Upload className="mb-2 size-6 text-slate-400" strokeWidth={1.75} />
      <div className="text-[13.5px] font-medium text-slate-800">Drop photographs here, or click to browse</div>
      <div className="mt-1 text-[12px] text-slate-500">The first photograph is marked as the front panel; adjust below.</div>
      <input ref={ref} type="file" accept="image/*" multiple hidden
        onChange={(e) => { onFiles(Array.from(e.target.files ?? [])); e.target.value = ""; }} />
    </div>
  );
}

function CameraCapture({ onFile }: { onFile: (f: File) => void }) {
  const video = useRef<HTMLVideoElement>(null);
  const [stream, setStream] = useState<MediaStream | null>(null);
  const [error, setError] = useState("");
  const fallback = useRef<HTMLInputElement>(null);

  useEffect(() => () => stream?.getTracks().forEach((t) => t.stop()), [stream]);

  const start = async () => {
    setError("");
    try {
      const s = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment", width: { ideal: 1920 } } });
      setStream(s);
      if (video.current) video.current.srcObject = s;
    } catch {
      setError("Camera access is unavailable. Use your device camera through the file picker instead.");
    }
  };
  const capture = () => {
    const v = video.current;
    if (!v) return;
    const canvas = document.createElement("canvas");
    canvas.width = v.videoWidth;
    canvas.height = v.videoHeight;
    canvas.getContext("2d")!.drawImage(v, 0, 0);
    canvas.toBlob((b) => b && onFile(new File([b], `capture_${Date.now()}.jpg`, { type: "image/jpeg" })), "image/jpeg", 0.92);
  };

  return (
    <div className="space-y-3">
      <div className="overflow-hidden rounded-lg border border-slate-200 bg-slate-900">
        <video ref={video} autoPlay playsInline muted className={cx("max-h-80 w-full object-contain", !stream && "hidden")} />
        {!stream && (
          <div className="flex h-48 flex-col items-center justify-center text-slate-400">
            <Camera className="mb-2 size-6" strokeWidth={1.75} />
            <span className="text-[13px]">Camera is off</span>
          </div>
        )}
      </div>
      {error && <Alert tone="warning">{error}</Alert>}
      <div className="flex flex-wrap gap-2">
        {stream ? <Button variant="primary" icon={Camera} onClick={capture}>Capture photograph</Button>
          : <Button icon={Camera} onClick={start}>Start camera</Button>}
        <Button variant="ghost" onClick={() => fallback.current?.click()}>Use device camera app</Button>
        <input ref={fallback} type="file" accept="image/*" capture="environment" hidden
          onChange={(e) => { const f = e.target.files?.[0]; if (f) onFile(f); e.target.value = ""; }} />
      </div>
    </div>
  );
}

function ScenarioPicker({ onLoad, active }: { onLoad: (s: Scenario) => Promise<void>; active?: string }) {
  const q = useQuery({ queryKey: ["scenarios"], queryFn: () => get<Scenario[]>("/demo/scenarios") });
  const [loading, setLoading] = useState<string | null>(null);
  if (q.isLoading) return <Spinner />;
  return (
    <div>
      <p className="mb-3 text-[12.5px] text-slate-500">Synthetic labels that exercise specific rules. Results are marked as demonstration data.</p>
      <ul className="divide-y divide-slate-100 rounded-lg border border-slate-200">
        {q.data?.map((s) => (
          <li key={s.key} className="flex items-start justify-between gap-4 px-4 py-3">
            <div className="min-w-0">
              <div className="flex items-center gap-2 text-[13.5px] font-medium text-slate-900">
                {s.title}{active === s.key && <Badge tone="blue">Loaded</Badge>}
              </div>
              <div className="mt-0.5 text-[12.5px] text-slate-500">{s.description}</div>
              <div className="mt-1 text-[12px] text-slate-600">Expected: {s.expected}</div>
            </div>
            <Button size="sm" loading={loading === s.key} onClick={async () => { setLoading(s.key); await onLoad(s); setLoading(null); }}>Load</Button>
          </li>
        ))}
      </ul>
    </div>
  );
}
