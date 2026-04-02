import React from "react"
import FabricSketchPad from "./components/FabricSketchPad"
import ResultsGrid from "./components/ResultsGrid"
import SearchControls from "./components/SearchControl"
import type { SearchResult } from "./types"

import { Button } from "@/components/ui/button"
import { Badge } from "@/components/ui/badge"
import { Separator } from "@/components/ui/separator"

import { X, Download, ExternalLink, Crosshair } from "lucide-react"

const BG = "#11111b"
const ACCENT = "#f38ba8"
const MUTED = "#2a2a31"

export default function App() {
    const apiBase = "/api"
    const userId = "demo-user"

    /* ── Search results state ── */
    const [results, setResults] = React.useState<SearchResult[]>([])
    const [selected, setSelected] = React.useState<string[]>([])
    const [lastLatency, setLastLatency] = React.useState<number | null>(null)

    /* ── Search params ── */
    const [params, setParams] = React.useState({
        queryText: "",
        wImg: 0.7,
        wEdge: 0.3,
        wTxt: 0.2,
        tagFilters: "",
        personalize: true,
    })

    /* ── Detail modal state ── */
    const [previewId, setPreviewId] = React.useState<string | null>(null)

    const padRef = React.useRef<any>(null)

    /* ── Callbacks ── */
    const onSearched = (r: any) => {
        setResults(r.results || r.hits || [])
        setLastLatency(r._latency_ms ?? null)
        setSelected([])
    }

    const onSearchClick = () => padRef.current?.searchNow?.()

    const onEditWithSelected = () => padRef.current?.editWithRefs?.(selected)

    const toggleSelect = (id: string) => {
        const sid = String(id)
        setSelected((s) =>
            s.includes(sid) ? s.filter((x) => x !== sid) : [...s, sid]
        )
    }

    const onImageClick = (id: string) => {
        setPreviewId(id)
    }

    const onUseAsTrace = (url: string) => {
        padRef.current?.setTraceImage?.(url)
    }

    /* ── Preview modal data ── */
    const previewResult: SearchResult | null = React.useMemo(() => {
        if (!previewId) return null
        return results.find((r) => r.id === previewId) ?? null
    }, [previewId, results])

    /* ── Close modal on Escape ── */
    React.useEffect(() => {
        const handler = (e: KeyboardEvent) => {
            if (e.key === "Escape") setPreviewId(null)
        }
        window.addEventListener("keydown", handler)
        return () => window.removeEventListener("keydown", handler)
    }, [])

    return (
        <div
            className="min-h-screen w-full"
            style={{ backgroundColor: BG, color: "#cdd6f4" }}
        >
            <div className="mx-auto max-w-[1600px] px-4 py-6">
                {/* ── Header ── */}
                <header className="mb-5 flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
                    <h1
                        className="text-2xl font-semibold tracking-tight"
                        style={{ color: ACCENT, margin: 0 }}
                    >
                        Clippy &mdash; Style-Aware Reference &amp; Generation
                    </h1>
                    <Button
                        onClick={onSearchClick}
                        className="self-start sm:self-auto"
                        style={{ backgroundColor: ACCENT, color: BG }}
                    >
                        Run Search
                    </Button>
                </header>

                {/* ── Search Controls ── */}
                <section
                    className="mb-4 rounded-lg border p-3"
                    style={{ borderColor: ACCENT }}
                >
                    <SearchControls
                        params={params}
                        onChange={setParams}
                        onSearch={onSearchClick}
                    />
                </section>

                {/* ── Sketch Pad ── */}
                <section>
                    <FabricSketchPad
                        ref={padRef}
                        userId={userId}
                        apiBase={apiBase}
                        searchParams={params}
                        results={results as any}
                        selectedIds={selected}
                        onSearched={onSearched}
                    />
                </section>

                {/* ── Action Bar ── */}
                <section
                    className="mt-4 flex flex-wrap items-center gap-3 rounded-lg border p-3"
                    style={{ borderColor: MUTED, background: "#0b0b10" }}
                >
                    <Button
                        onClick={onEditWithSelected}
                        disabled={!selected.length}
                        style={{
                            backgroundColor: selected.length ? ACCENT : MUTED,
                            color: selected.length ? BG : "#6c7086",
                        }}
                    >
                        Generate with Selected Styles
                    </Button>

                    <Separator
                        orientation="vertical"
                        className="hidden h-6 sm:block"
                        style={{ backgroundColor: MUTED }}
                    />

                    <div className="flex items-center gap-2">
                        <Badge
                            variant="outline"
                            className="text-xs"
                            style={{
                                borderColor: selected.length ? ACCENT : MUTED,
                                color: selected.length ? ACCENT : "#6c7086",
                            }}
                        >
                            {selected.length} selected
                        </Badge>
                        {lastLatency !== null && (
                            <span className="text-xs" style={{ color: "#6c7086" }}>
                                Last query: {lastLatency} ms
                            </span>
                        )}
                    </div>

                    {results.length > 0 && (
                        <div className="ml-auto flex gap-2">
                            <Button
                                size="sm" variant="outline" className="text-xs"
                                style={{ borderColor: ACCENT, color: ACCENT, backgroundColor: "transparent" }}
                                onClick={() => setSelected(results.map((r) => String(r.id)))}
                            >
                                Select All
                            </Button>
                            <Button
                                size="sm" variant="outline" className="text-xs"
                                style={{ borderColor: MUTED, color: "#a6adc8", backgroundColor: "transparent" }}
                                onClick={() => setSelected([])}
                                disabled={!selected.length}
                            >
                                Clear
                            </Button>
                        </div>
                    )}
                </section>

                {/* ── Results ── */}
                <section
                    className="mt-4 rounded-lg border"
                    style={{ borderColor: ACCENT }}
                >
                    <div
                        className="flex items-center gap-2 border-b px-3 py-2"
                        style={{ borderColor: MUTED, color: "#cdd6f4" }}
                    >
                        <span className="text-sm font-medium">Results</span>
                        {results.length > 0 && (
                            <Badge
                                variant="outline" className="text-[10px]"
                                style={{ borderColor: MUTED, color: "#a6adc8" }}
                            >
                                {results.length}
                            </Badge>
                        )}
                    </div>
                    <div className="p-3">
                        <ResultsGrid
                            apiBase={apiBase}
                            userId={userId}
                            results={results}
                            selected={selected}
                            onToggleSelect={toggleSelect}
                            onImageClick={onImageClick}
                            onUseAsTrace={onUseAsTrace}
                        />
                    </div>
                </section>
            </div>

            {/* ── Image Preview Modal ── */}
            {previewResult && (
                <div
                    className="fixed inset-0 z-50 flex items-center justify-center"
                    style={{ backgroundColor: "rgba(0,0,0,0.75)" }}
                    onClick={() => setPreviewId(null)}
                >
                    <div
                        className="relative mx-4 flex max-h-[90vh] w-full max-w-2xl flex-col overflow-hidden rounded-xl border"
                        style={{
                            backgroundColor: "#0b0b10",
                            borderColor: ACCENT,
                            boxShadow: "0 0 40px rgba(243,139,168,0.15)",
                        }}
                        onClick={(e) => e.stopPropagation()}
                    >
                        {/* Close button */}
                        <button
                            className="absolute right-3 top-3 z-10 flex h-8 w-8 items-center justify-center rounded-full transition-colors hover:opacity-80"
                            style={{
                                background: "rgba(11,11,16,0.85)",
                                border: `1px solid ${MUTED}`,
                                color: "#cdd6f4",
                            }}
                            onClick={() => setPreviewId(null)}
                        >
                            <X className="h-4 w-4" />
                        </button>

                        {/* Full-size image */}
                        <div
                            className="flex-shrink-0 overflow-hidden"
                            style={{ background: BG }}
                        >
                            <img
                                src={`${apiBase}/image/${previewResult.id}?w=1024`}
                                alt={previewResult.id}
                                className="mx-auto block max-h-[50vh] w-full object-contain"
                            />
                        </div>

                        {/* Detail info */}
                        <div className="flex-1 overflow-y-auto p-4">
                            {/* Score */}
                            <div className="mb-3 flex items-center gap-2">
                                <span
                                    className="text-xs font-medium uppercase tracking-wider"
                                    style={{ color: "#6c7086" }}
                                >
                                    Score
                                </span>
                                <Badge
                                    variant="outline"
                                    style={{ borderColor: ACCENT, color: ACCENT }}
                                >
                                    {(previewResult.score || 0).toFixed(3)}
                                </Badge>
                                {previewResult.payload?.style_cluster && (
                                    <Badge
                                        variant="outline"
                                        style={{ borderColor: MUTED, color: "#a6adc8" }}
                                    >
                                        {previewResult.payload.style_cluster}
                                    </Badge>
                                )}
                            </div>

                            {/* All tags */}
                            {previewResult.payload?.tags_all &&
                                previewResult.payload.tags_all.length > 0 && (
                                    <div className="mb-3">
                                        <span
                                            className="mb-1.5 block text-xs font-medium uppercase tracking-wider"
                                            style={{ color: "#6c7086" }}
                                        >
                                            Tags
                                        </span>
                                        <div className="flex flex-wrap gap-1.5">
                                            {previewResult.payload.tags_all.map((t) => (
                                                <Badge
                                                    key={t}
                                                    variant="outline"
                                                    className="text-[11px]"
                                                    style={{
                                                        borderColor: MUTED,
                                                        color: "#9399b2",
                                                    }}
                                                >
                                                    {t}
                                                </Badge>
                                            ))}
                                        </div>
                                    </div>
                                )}

                            <Separator
                                className="my-3"
                                style={{ backgroundColor: MUTED }}
                            />

                            {/* Action buttons */}
                            <div className="flex flex-wrap items-center gap-2">
                                <Button
                                    size="sm"
                                    style={{
                                        backgroundColor: ACCENT,
                                        color: BG,
                                    }}
                                    onClick={() => {
                                        padRef.current?.setTraceImage?.(
                                            `${apiBase}/image/${previewResult.id}?w=1024`
                                        )
                                        setPreviewId(null)
                                    }}
                                >
                                    <Crosshair className="mr-1 h-4 w-4" />
                                    Use as Trace
                                </Button>

                                <Button
                                    size="sm"
                                    variant="outline"
                                    style={{
                                        borderColor: selected.includes(String(previewResult.id))
                                            ? ACCENT
                                            : MUTED,
                                        color: selected.includes(String(previewResult.id))
                                            ? ACCENT
                                            : "#a6adc8",
                                        backgroundColor: "transparent",
                                    }}
                                    onClick={() => toggleSelect(previewResult.id)}
                                >
                                    {selected.includes(String(previewResult.id))
                                        ? "Deselect"
                                        : "Select"}
                                </Button>

                                {previewResult.payload?.source_post_url && (
                                    <a
                                        href={previewResult.payload.source_post_url}
                                        target="_blank"
                                        rel="noreferrer"
                                    >
                                        <Button
                                            size="sm"
                                            variant="outline"
                                            style={{
                                                borderColor: MUTED,
                                                color: "#a6adc8",
                                                backgroundColor: "transparent",
                                            }}
                                        >
                                            <ExternalLink className="mr-1 h-4 w-4" />
                                            Source
                                        </Button>
                                    </a>
                                )}

                                <Button
                                    size="sm"
                                    variant="outline"
                                    style={{
                                        borderColor: MUTED,
                                        color: "#a6adc8",
                                        backgroundColor: "transparent",
                                    }}
                                    onClick={async () => {
                                        try {
                                            const resp = await fetch(
                                                `${apiBase}/image/${previewResult.id}?w=1024`
                                            )
                                            const blob = await resp.blob()
                                            const url = URL.createObjectURL(blob)
                                            const a = document.createElement("a")
                                            a.href = url
                                            a.download = `${previewResult.id}.png`
                                            document.body.appendChild(a)
                                            a.click()
                                            document.body.removeChild(a)
                                            URL.revokeObjectURL(url)
                                        } catch {
                                            /* silent */
                                        }
                                    }}
                                >
                                    <Download className="mr-1 h-4 w-4" />
                                    Download
                                </Button>
                            </div>
                        </div>
                    </div>
                </div>
            )}
        </div>
    )
}
