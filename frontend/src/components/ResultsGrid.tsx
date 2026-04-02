import { Download, Crosshair } from "lucide-react"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import type { SearchResult } from "../types"

const ACCENT = "#f38ba8"
const MUTED = "#2a2a31"
const BG = "#11111b"

type Props = {
    apiBase?: string
    userId: string
    results: SearchResult[]
    selected: string[]
    onToggleSelect: (id: string) => void
    onImageClick?: (id: string) => void
    onUseAsTrace?: (imageUrl: string) => void
}

export default function ResultsGrid({
    apiBase = "/api",
    userId,
    results,
    selected,
    onToggleSelect,
    onImageClick,
    onUseAsTrace,
}: Props) {
    const sendFeedback = async (
        image_id: string,
        action: "click" | "save",
        style?: string
    ) => {
        try {
            await fetch(`${apiBase}/feedback`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ user_id: userId, image_id, action, style }),
            })
        } catch {
            /* silent */
        }
    }

    const handleDownload = async (id: string) => {
        try {
            const resp = await fetch(`${apiBase}/image/${id}?w=1024`)
            const blob = await resp.blob()
            const url = URL.createObjectURL(blob)
            const a = document.createElement("a")
            a.href = url
            a.download = `${id}.png`
            document.body.appendChild(a)
            a.click()
            document.body.removeChild(a)
            URL.revokeObjectURL(url)
        } catch {
            /* silent */
        }
    }

    if (results.length === 0) {
        return (
            <div
                className="flex items-center justify-center rounded-lg py-16 text-sm"
                style={{ color: "#6c7086" }}
            >
                No results yet. Draw something and search.
            </div>
        )
    }

    return (
        <div className="grid gap-4" style={{ gridTemplateColumns: "repeat(auto-fill, minmax(220px, 1fr))" }}>
            {results.map((r) => {
                const isSel = selected.includes(String(r.id))
                const style = r.payload?.style_cluster
                const tags = r.payload?.tags_all?.slice(0, 5) || []
                const imgUrl = `${apiBase}/image/${r.id}?w=512`

                return (
                    <div
                        key={r.id}
                        className="group relative overflow-hidden rounded-lg border-2 transition-all duration-200 ease-out hover:scale-[1.02]"
                        style={{
                            background: isSel ? "rgba(243,139,168,0.08)" : "#0b0b10",
                            borderColor: isSel ? ACCENT : MUTED,
                            boxShadow: isSel
                                ? `0 0 16px rgba(243,139,168,0.25)`
                                : "none",
                        }}
                    >
                        {/* Image area -- click opens detail */}
                        <div className="relative">
                            <img
                                src={imgUrl}
                                alt={r.id}
                                loading="lazy"
                                className="block w-full cursor-pointer object-cover transition-all duration-200 group-hover:brightness-110"
                                style={{ aspectRatio: "1/1" }}
                                onClick={() => {
                                    onImageClick?.(r.id)
                                    sendFeedback(r.id, "click", style)
                                }}
                            />

                            {/* Overlay buttons — visible on hover */}
                            <div className="absolute inset-x-0 top-0 z-20 flex items-start justify-between p-2">
                                <button
                                    className="flex h-8 w-8 items-center justify-center rounded-lg opacity-0 transition-opacity duration-150 group-hover:opacity-100"
                                    style={{
                                        background: "rgba(11,11,16,0.8)",
                                        border: `1px solid ${MUTED}`,
                                        backdropFilter: "blur(4px)",
                                        color: "#cdd6f4",
                                    }}
                                    onClick={(e) => { e.stopPropagation(); handleDownload(r.id) }}
                                    title="Download"
                                >
                                    <Download className="h-4 w-4" />
                                </button>
                                <button
                                    className={`rounded-lg px-3 py-1.5 text-xs font-medium transition-all duration-150 ${isSel ? "" : "opacity-0 group-hover:opacity-100"}`}
                                    style={{
                                        background: isSel ? ACCENT : "rgba(11,11,16,0.8)",
                                        color: isSel ? BG : ACCENT,
                                        border: `1px solid ${ACCENT}`,
                                        backdropFilter: "blur(4px)",
                                    }}
                                    onClick={(e) => { e.stopPropagation(); onToggleSelect(r.id) }}
                                >
                                    {isSel ? "Selected" : "Select"}
                                </button>
                            </div>
                        </div>

                        {/* Info area */}
                        <div className="p-3" style={{ color: "#cdd6f4" }}>
                            <div className="flex items-center gap-1.5">
                                <Badge variant="outline" className="text-[11px]" style={{ borderColor: MUTED, color: "#a6adc8" }}>
                                    {(r.score || 0).toFixed(3)}
                                </Badge>
                                {style && (
                                    <Badge variant="outline" className="text-[11px]" style={{ borderColor: MUTED, color: ACCENT }}>
                                        {style}
                                    </Badge>
                                )}
                            </div>

                            {tags.length > 0 && (
                                <div className="mt-2 flex flex-wrap gap-1">
                                    {tags.map((t) => (
                                        <span key={t} className="rounded px-1.5 py-0.5 text-[11px]" style={{ border: `1px solid ${MUTED}`, color: "#9399b2" }}>
                                            {t}
                                        </span>
                                    ))}
                                </div>
                            )}

                            <div className="mt-3 flex flex-wrap items-center gap-2">
                                {onUseAsTrace && (
                                    <Button size="sm" variant="outline" className="h-8 gap-1.5 px-3 text-xs"
                                        style={{ borderColor: ACCENT, color: ACCENT, backgroundColor: "transparent" }}
                                        onClick={(e) => { e.stopPropagation(); onUseAsTrace(imgUrl) }}
                                    >
                                        <Crosshair className="h-3.5 w-3.5" /> Trace
                                    </Button>
                                )}
                                <Button size="sm" variant="outline" className="h-8 px-3 text-xs"
                                    style={{ borderColor: MUTED, color: "#a6adc8", backgroundColor: "transparent" }}
                                    onClick={() => sendFeedback(r.id, "save", style)}
                                >
                                    Save
                                </Button>
                                {r.payload?.source_post_url && (
                                    <a href={r.payload.source_post_url} target="_blank" rel="noreferrer"
                                        className="inline-flex h-8 items-center rounded-md px-3 text-xs transition-colors hover:opacity-80"
                                        style={{ border: `1px solid ${MUTED}`, color: "#a6adc8" }}
                                    >
                                        Source
                                    </a>
                                )}
                            </div>
                        </div>
                    </div>
                )
            })}
        </div>
    )
}
