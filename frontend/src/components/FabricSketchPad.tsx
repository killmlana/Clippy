// src/components/FabricSketchPad.tsx
import {
  useEffect,
  useRef,
  useState,
  useCallback,
  forwardRef,
  useImperativeHandle,
  useMemo,
} from "react"
// --- Fabric import made robust across ESM/CJS/Vite variants ---
import * as fabricNS from "fabric"
const fabric: typeof import("fabric").fabric =
  (fabricNS as any).fabric ?? (fabricNS as any)

import { Button } from "@/components/ui/button"
import { Badge } from "@/components/ui/badge"
import { Slider } from "@/components/ui/slider"
import { Separator } from "@/components/ui/separator"

// icons
import {
  Brush,
  Layers,
  Undo2,
  Eraser,
  Search,
  WandSparkles,
  Download,
  X,
  ImageIcon,
  Eye,
  EyeOff,
  Trash2,
  ZoomIn,
} from "lucide-react"

export type FabricSketchPadHandle = {
  searchNow: () => Promise<void>
  editWithRefs: (ids: string[]) => Promise<void>
  setTraceImage: (url: string) => void
}

export type FabricSketchPadProps = {
  userId: string
  apiBase?: string
  initialBrushSize?: number
  results?: Hit[]
  selectedIds?: string[]
  onSearched?: (resp: any) => void
  /**
   * Optional: tap into the ready-to-send package (FormData + JSON) before we POST.
   */
  // @ts-ignore
  onEdited?: (pkg: {
    formData: FormData
    json: any
    meta: {
      refs: Array<any>
      mask_bbox?: { x: number; y: number; w: number; h: number }
      sketchBytes: number
      maskBytes: number
      imageMode: "rgb-on-white"
      maskMode: "white_edit_black_keep"
      model?: string
    }
  }) => void
  searchParams?: {
    queryText?: string
    wImg?: number
    wEdge?: number
    wTxt?: number
    tagFilters?: string
    personalize?: boolean
  }
}

const BG = "#11111b"
const ACCENT = "#f38ba8"
const CANVAS_WIDTH = 900
const CANVAS_HEIGHT = 600

// Allowlisted style tags (max 2 at a time)
const STYLE_TAGS_ALLOWLIST = [
  "still_life",
  "portrait",
  "character_design",
  "landscape",
  "cityscape",
  "pop_art",
  "surrealism",
  "impressionism",
  "minimalism",
  "art_nouveau",
  "art_deco",
  "vaporwave",
  "cyberpunk",
  "manga_style",
  "vector_art",
  "pixel_art",
  "line_art",
  "cel_shading",
  "soft_shading",
  "dutch_angle",
  "negative_space",
  "symmetry",
  "close_up",
  "isometric",
  "monochrome",
  "neon_lights",
  "pastel_palettes",
  "pastel_colors",
  "bokeh",
  "vignetting",
  "anatomy",
  "abstract",
  "abstract_background",
] as const

function dataURLToBlob(dataURL: string): Blob {
  const [meta, content] = dataURL.split(",")
  const isBase64 = /;base64$/.test(meta) || /;base64;/.test(meta)
  const byteString = isBase64 ? atob(content) : decodeURIComponent(content)
  const mimeMatch = meta.match(/data:([^;]+)/)
  const mime = mimeMatch ? mimeMatch[1] : "image/png"
  const ia = new Uint8Array(byteString.length)
  for (let i = 0; i < byteString.length; i++) ia[i] = byteString.charCodeAt(i)
  return new Blob([ia], { type: mime })
}

type Hit = {
  id: string | number
  score?: number
  image_url?: string
  preview_url?: string
  path?: string
  payload?: Record<string, any>
  [k: string]: any
}

const MAX_STYLE_TAGS = 2

const FabricSketchPadImpl = (
  {
    userId,
    apiBase = "/api",
    initialBrushSize = 4,
    results: externalResults = [],
    selectedIds: externalSelectedIds = [],
    onSearched,
    // @ts-ignore
    onEdited,
    searchParams,
  }: FabricSketchPadProps,
  ref: any,
) => {
  const lineRef = useRef<HTMLCanvasElement>(null)
  const maskRef = useRef<HTMLCanvasElement>(null)
  const containerRef = useRef<HTMLDivElement>(null)

  const [lineCanvas, setLineCanvas] = useState<fabric.Canvas | null>(null)
  const [maskCanvas, setMaskCanvas] = useState<fabric.Canvas | null>(null)
  const [activeLayer, setActiveLayer] = useState<"line" | "mask">("line")
  const [brushSize, setBrushSize] = useState<number>(initialBrushSize)
  const [lineHistory, setLineHistory] = useState<Array<fabric.Object>>([])
  const [maskHistory, setMaskHistory] = useState<Array<fabric.Object>>([])
  const [maskDrawCount, setMaskDrawCount] = useState(0)
  // @ts-ignore
  const maskHasPaint = maskDrawCount > 0

  // style tag selection for promptless customization
  const [styleTags, setStyleTags] = useState<string[]>([])

  // generating overlay state
  const [isGenerating, setIsGenerating] = useState(false)

  // generated image pane
  const [generatedImageUrl, setGeneratedImageUrl] = useState<string | null>(
    null,
  )

  // trace layer state
  const [traceImageUrl, setTraceImageUrl] = useState<string | null>(null)
  const [traceOpacity, setTraceOpacity] = useState(0.3)
  const [traceScale, setTraceScale] = useState(1.0)
  const [traceVisible, setTraceVisible] = useState(true)
  const [tracePos, setTracePos] = useState({ x: 0, y: 0 })
  const traceDragRef = useRef<{ startX: number; startY: number; origX: number; origY: number } | null>(null)

  // keep wrapper refs so we can control stacking
  const lineWrapRef = useRef<HTMLElement | null>(null)
  const maskWrapRef = useRef<HTMLElement | null>(null)

  // track whether canvases have been initialized
  const canvasInitRef = useRef(false)

  // ---- helpers
  function applyFabricSizing(
    c: fabric.Canvas,
    cssW: number,
    cssH: number,
    dpr: number,
  ) {
    c.setDimensions(
      { width: Math.floor(cssW * dpr), height: Math.floor(cssH * dpr) },
      { backstoreOnly: true },
    )
    c.setDimensions({ width: cssW, height: cssH }, { cssOnly: true })
  }

  function ensureBrush(c: fabric.Canvas, color: string, px: number) {
    // PencilBrush exists under fabric namespace in v5+
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    c.freeDrawingBrush = new (fabric as any).PencilBrush(c)
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    ;(c.freeDrawingBrush as any).color = color
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    ;(c.freeDrawingBrush as any).width = px
  }

  function getHitEl(c: fabric.Canvas): HTMLElement | null {
    const anyC = c as any
    if (typeof anyC.getSelectionElement === "function")
      return anyC.getSelectionElement()
    return (
      (anyC.upperCanvasEl as HTMLElement) ||
      (anyC.lowerCanvasEl as HTMLElement) ||
      null
    )
  }

  function captureWrapper(c: fabric.Canvas): HTMLElement | null {
    const anyC = c as any
    const upper = anyC.upperCanvasEl as HTMLElement | undefined
    const wrap =
      upper?.parentElement ??
      (anyC.lowerCanvasEl as HTMLElement | undefined)?.parentElement ??
      null
    return wrap ?? null
  }

  function styleWrapper(
    el: HTMLElement | null,
    cssW: number,
    cssH: number,
    z: number,
  ) {
    if (!el) return
    Object.assign(el.style, {
      position: "absolute",
      justifySelf: "center",
      inset: "0",
      width: `${cssW}px`,
      height: `${cssH}px`,
      zIndex: String(z),
      pointerEvents: "auto",
    } as Partial<CSSStyleDeclaration>)
  }

  // ---- URL & inlining helpers ----

  function normalizeApiBase(base?: string) {
    const b = (base || "").trim()
    if (!b) return ""
    const noLead = b.replace(/^\/+/, "")
    return "/" + noLead.replace(/\/+$/, "")
  }

  function resolveToApi(u: string | undefined, apiBase: string) {
    if (!u) return u
    if (/^(data:|https?:\/\/)/i.test(u)) return u
    const api = normalizeApiBase(apiBase)
    if (u.startsWith("/")) {
      return window.location.origin + (u.startsWith(api + "/") ? u : api + u)
    }
    return window.location.origin + api + "/" + u.replace(/^\/+/, "")
  }

  async function fetchImageAsDataURL(u: string) {
    const res = await fetch(u, {
      credentials: "same-origin",
      headers: { Accept: "image/*" },
    })
    const ct = (res.headers.get("content-type") || "").toLowerCase()
    if (!ct.startsWith("image/")) {
      throw new Error(`Non-image content-type: ${ct}`)
    }
    const blob = await res.blob()
    return await blobToDataURL(blob)
  }

  function blobToDataURL(b: Blob): Promise<string> {
    return new Promise((resolve) => {
      const fr = new FileReader()
      fr.onloadend = () => resolve(String(fr.result))
      fr.readAsDataURL(b)
    })
  }

  async function inlineRefs(refs: any[], apiBase: string): Promise<any[]> {
    const out: any[] = []
    for (const r of refs) {
      const current = r?.image_url as string | undefined
      if (!current) {
        out.push(r)
        continue
      }
      const resolved = resolveToApi(current, apiBase)
      if (!resolved) {
        out.push(r)
        continue
      }
      if (resolved.startsWith("data:")) {
        out.push({ ...r, image_url: resolved })
        continue
      }
      try {
        const data = await fetchImageAsDataURL(resolved)
        out.push({ ...r, image_url: data })
      } catch (e) {
        console.warn("inlineRefs: failed to inline", resolved, e)
        out.push(r)
      }
    }
    return out
  }

  // ---- Canvas initialization ----
  useEffect(() => {
    if (!lineRef.current || !maskRef.current) return
    if (canvasInitRef.current) return
    canvasInitRef.current = true

    const dpr = window.devicePixelRatio || 1
    const cssW = CANVAS_WIDTH
    const cssH = CANVAS_HEIGHT

    const line = new fabric.Canvas(lineRef.current, {
      isDrawingMode: true,
      selection: false,
      enableRetinaScaling: false,
      backgroundColor: "rgba(0,0,0,0)",
    })
    const mask = new fabric.Canvas(maskRef.current, {
      isDrawingMode: false,
      selection: false,
      backgroundColor: "rgba(0,0,0,0)",
      enableRetinaScaling: false,
    })

    applyFabricSizing(line, cssW, cssH, dpr)
    applyFabricSizing(mask, cssW, cssH, dpr)

    ensureBrush(line, ACCENT, initialBrushSize * dpr)
    ensureBrush(mask, "#ffffff", initialBrushSize * dpr)

    lineWrapRef.current = captureWrapper(line)
    maskWrapRef.current = captureWrapper(mask)
    styleWrapper(lineWrapRef.current, cssW, cssH, 2)
    styleWrapper(maskWrapRef.current, cssW, cssH, 3)

    const addHandler = (layer: "line" | "mask", obj: fabric.Object) => {
      if (layer === "line") setLineHistory((h) => [...h, obj])
      else setMaskHistory((h) => [...h, obj])
    }
    const onLinePath = (e: any) => {
      if (e?.path) addHandler("line", e.path)
    }
    const onMaskPath = (e: any) => {
      if (e?.path) {
        addHandler("mask", e.path)
        setMaskDrawCount((n) => n + 1)
      }
    }

    line.on("path:created", onLinePath)
    mask.on("path:created", onMaskPath)

    setLineCanvas(line)
    setMaskCanvas(mask)

    return () => {
      line.off("path:created", onLinePath)
      mask.off("path:created", onMaskPath)
      line.dispose()
      mask.dispose()
      setLineCanvas(null)
      setMaskCanvas(null)
      lineWrapRef.current = null
      maskWrapRef.current = null
      canvasInitRef.current = false
    }
  }, [initialBrushSize])

  useEffect(() => {
    const dpr = window.devicePixelRatio || 1
    if (lineCanvas?.freeDrawingBrush)
      (lineCanvas.freeDrawingBrush as any).width = brushSize * dpr
    if (maskCanvas?.freeDrawingBrush)
      (maskCanvas.freeDrawingBrush as any).width = brushSize * dpr
  }, [brushSize, lineCanvas, maskCanvas])

  useEffect(() => {
    if (!lineCanvas || !maskCanvas) return
    const lineOn = activeLayer === "line"
    const maskOn = activeLayer === "mask"

    if (lineWrapRef.current && maskWrapRef.current) {
      if (lineOn) {
        lineWrapRef.current.style.zIndex = "3"
        maskWrapRef.current.style.zIndex = "2"
      } else {
        lineWrapRef.current.style.zIndex = "2"
        maskWrapRef.current.style.zIndex = "3"
      }
    }

    lineCanvas.isDrawingMode = lineOn
    maskCanvas.isDrawingMode = maskOn

    const lineHit = getHitEl(lineCanvas)
    const maskHit = getHitEl(maskCanvas)
    if (lineHit) lineHit.style.pointerEvents = lineOn ? "auto" : "none"
    if (maskHit) maskHit.style.pointerEvents = maskOn ? "auto" : "none"

    lineCanvas.selection = lineOn
    maskCanvas.selection = maskOn
    lineCanvas.forEachObject((o) => (o.evented = lineOn))
    maskCanvas.forEachObject((o) => (o.evented = maskOn))
  }, [activeLayer, lineCanvas, maskCanvas])

  const undo = useCallback(() => {
    if (activeLayer === "line" && lineCanvas) {
      const obj = lineHistory[lineHistory.length - 1]
      if (obj) {
        lineCanvas.remove(obj)
        setLineHistory((h) => h.slice(0, -1))
        lineCanvas.requestRenderAll()
      }
    }
    if (activeLayer === "mask" && maskCanvas) {
      const obj = maskHistory[maskHistory.length - 1]
      if (obj) {
        maskCanvas.remove(obj)
        setMaskHistory((h) => h.slice(0, -1))
        maskCanvas.requestRenderAll()
      }
    }
  }, [activeLayer, lineCanvas, maskCanvas, lineHistory, maskHistory])

  const clearLayer = useCallback(() => {
    const dpr = window.devicePixelRatio || 1
    if (activeLayer === "line" && lineCanvas) {
      lineCanvas.clear()
      lineCanvas.setBackgroundColor("rgba(0,0,0,0)" as any, () => {})
      setLineHistory([])
      ensureBrush(lineCanvas, ACCENT, dpr * brushSize)
    }
    if (activeLayer === "mask" && maskCanvas) {
      maskCanvas.clear()
      maskCanvas.setBackgroundColor("rgba(0,0,0,0)" as any, () => {})
      setMaskHistory([])
      setMaskDrawCount(0)
      ensureBrush(maskCanvas, "#ffffff", dpr * brushSize)
    }
  }, [activeLayer, lineCanvas, maskCanvas, brushSize])

  const exportSketchRGB = useCallback((): Blob | null => {
    if (!lineCanvas) return null
    lineCanvas.discardActiveObject()
    lineCanvas.requestRenderAll()
    const src = lineCanvas.toCanvasElement(1)
    const w = src.width,
      h = src.height
    const out = document.createElement("canvas")
    out.width = w
    out.height = h
    const ctx = out.getContext("2d")
    if (!ctx) return null
    ctx.fillStyle = "#fff"
    ctx.fillRect(0, 0, w, h)
    ctx.drawImage(src, 0, 0)
    return dataURLToBlob(out.toDataURL("image/png"))
  }, [lineCanvas])

  // --- Results helpers
  function hitId(h: Hit): string {
    return String(h.id ?? (h.point?.id ?? h.payload?.id))
  }
  function hitScore(h: Hit): number | undefined {
    return (h.score ?? h.payload?.score) as number | undefined
  }
  function hitImageUrl(h: Hit): string | undefined {
    const fromPayload = h.payload?.image_url || h.payload?.preview_url
    const direct = h.image_url || h.preview_url || fromPayload
    if (direct) return resolveToApi(direct as string, apiBase)
    const id = hitId(h)
    return `${normalizeApiBase(apiBase)}/image/${encodeURIComponent(id)}`
  }

  const postSearch = useCallback(async () => {
    if (!lineCanvas || lineCanvas.getObjects().length === 0) return
    const sketchRGB = exportSketchRGB()
    if (!sketchRGB) return

    const fd = new FormData()
    fd.append("user_id", userId)
    fd.append("sketch", sketchRGB, "sketch.png")
    fd.append("image", sketchRGB, "image.png")

    if (searchParams?.queryText) fd.append("query_text", searchParams.queryText)
    if (typeof searchParams?.wImg === "number") {
      fd.append("w_img", String(searchParams.wImg))
      fd.append("w_image", String(searchParams.wImg))
    }
    if (typeof searchParams?.wEdge === "number") {
      fd.append("w_edge", String(searchParams.wEdge))
      fd.append("w_edges", String(searchParams.wEdge))
    }
    if (typeof searchParams?.wTxt === "number") {
      fd.append("w_txt", String(searchParams.wTxt))
      fd.append("w_text", String(searchParams.wTxt))
    }
    if (searchParams?.tagFilters)
      fd.append("tag_filters", searchParams.tagFilters)
    if (typeof searchParams?.personalize === "boolean")
      fd.append("personalize", String(searchParams.personalize))

    fd.append("meta_sketch_bytes", String(sketchRGB.size))

    const t0 = performance.now()
    const resp = await fetch(`${apiBase}/search/hybrid`, {
      method: "POST",
      body: fd,
    })
    const json = await resp.json()
    const latency = Math.round(performance.now() - t0)
    ;(json as any)._latency_ms = latency

    onSearched?.(json)
    setStyleTags([]) // reset style tags on new search
  }, [apiBase, userId, exportSketchRGB, onSearched, searchParams, lineCanvas])

  // ---- Style tags UI -- strict allowlist + nicer active state
  const availableStyleTags: string[] = useMemo(() => {
    return STYLE_TAGS_ALLOWLIST as unknown as string[]
  }, [])

  const toggleStyleTag = (t: string) => {
    setStyleTags((prev) => {
      const allowed = (STYLE_TAGS_ALLOWLIST as readonly string[]).includes(t)
      if (!allowed) return prev
      if (prev.includes(t)) return prev.filter((x) => x !== t)
      const next = [...prev, t]
      if (next.length > MAX_STYLE_TAGS)
        next.splice(0, next.length - MAX_STYLE_TAGS)
      return next
    })
  }

  // --- selection / ref helpers (kept for generation paths)
  function buildRefsFromSelection(hs: Hit[], ids: string[]) {
    const strIds = ids.map(String)
    const selectedHits = hs.filter((h) =>
      strIds.includes(String(h.id ?? h.payload?.id)),
    )
    return selectedHits.slice(0, 6).map((h) => {
      const id = String(h.id ?? h.payload?.id)
      const img = hitImageUrl(h)
      const tagsAll =
        (h.payload?.tags_all as string[] | undefined) ||
        (h.payload?.tags as string[] | undefined) ||
        []
      return {
        id,
        tags: tagsAll,
        palette:
          (h.payload?.palette as string[] | undefined) ||
          (h.payload?.palette_hex as string[] | undefined) ||
          [],
        caption:
          (h.payload?.caption as string | undefined) ||
          (h.payload?.title as string | undefined) ||
          "",
        image_url: img,
        score: hitScore(h),
      }
    })
  }

  // ---- GENERATE: Style + Sketch (STYLE ref + CONTROL/SCRIBBLE + sketch analysis prompt)
  const emitCustomizeFromSketch = useCallback(
    async (refIds: string[] = [], n = 4) => {
      const sketchRGB = exportSketchRGB()
      if (!sketchRGB) return

      const ids = refIds.length ? refIds : externalSelectedIds
      const chosen = ids.length ? [ids[0]] : []
      const refsRaw = buildRefsFromSelection(externalResults as Hit[], chosen)
      const refs = await inlineRefs(refsRaw.slice(0, 1), apiBase)

      const image_url = await blobToDataURL(sketchRGB)
      const filteredTags = styleTags
        .filter((t) =>
          (STYLE_TAGS_ALLOWLIST as readonly string[]).includes(t),
        )
        .slice(0, 2)

      const json = {
        refs, // first ref = STYLE
        image_url, // sketch (scribble control will be created server-side)
        style_tags: filteredTags,
        n,
        model: "auto",
      }

      setIsGenerating(true)
      try {
        const resp = await fetch(`${apiBase}/generate_image`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(json),
        })
        const out = await resp.json()
        const b64 = out?.data?.[0]?.b64_json
        if (!b64) return
        const url = `data:image/png;base64,${b64}`
        setGeneratedImageUrl(url)
      } finally {
        setIsGenerating(false)
      }
    },
    [apiBase, exportSketchRGB, styleTags, externalResults, externalSelectedIds],
  )

  // ---- GENERATE: Subject + Sketch (SUBJECT ref + CONTROL/SCRIBBLE + sketch analysis prompt)
  const emitSubjectFromSketch = useCallback(
    async (refIds: string[] = [], n = 1) => {
      const sketchRGB = exportSketchRGB()
      if (!sketchRGB) return

      const ids = refIds.length ? refIds : externalSelectedIds
      const chosen = ids.length ? [ids[0]] : []
      const [subjectRef] = await inlineRefs(
        buildRefsFromSelection(externalResults as Hit[], chosen).slice(0, 1),
        apiBase,
      )
      if (!subjectRef) return

      const filteredTags = styleTags
        .filter((t) =>
          (STYLE_TAGS_ALLOWLIST as readonly string[]).includes(t),
        )
        .slice(0, 2)
      const image_url = await blobToDataURL(sketchRGB)
      const json = {
        subject_ref: subjectRef,
        image_url,
        style_tags: filteredTags,
        subject_type_default: "SUBJECT_TYPE_PERSON",
        n,
        model: "auto",
      }

      setIsGenerating(true)
      try {
        const resp = await fetch(`${apiBase}/generate_image`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(json),
        })
        const out = await resp.json()
        const b64 = out?.data?.[0]?.b64_json
        if (!b64) return
        const url = `data:image/png;base64,${b64}`
        setGeneratedImageUrl(url)
      } finally {
        setIsGenerating(false)
      }
    },
    [apiBase, exportSketchRGB, styleTags, externalResults, externalSelectedIds],
  )

  // ---- trace image helper ----
  const setTraceImageFromUrl = useCallback((url: string) => {
    setTraceImageUrl(url)
    setTraceOpacity(0.3)
    setTraceScale(1.0)
    setTraceVisible(true)
    setTracePos({ x: 0, y: 0 })
  }, [])

  const clearTrace = useCallback(() => {
    setTraceImageUrl(null)
  }, [])

  // ---- download helper ----
  const downloadGeneratedImage = useCallback(() => {
    if (!generatedImageUrl) return
    const a = document.createElement("a")
    a.href = generatedImageUrl
    a.download = `clippy-generated-${Date.now()}.png`
    document.body.appendChild(a)
    a.click()
    document.body.removeChild(a)
  }, [generatedImageUrl])

  useImperativeHandle(
    ref,
    () => ({
      searchNow: postSearch,
      editWithRefs: (ids: string[]) => emitCustomizeFromSketch(ids, 4),
      setTraceImage: setTraceImageFromUrl,
    }),
    [postSearch, emitCustomizeFromSketch, setTraceImageFromUrl],
  )

  return (
    <div ref={containerRef} className="w-full" style={{ maxWidth: traceImageUrl ? CANVAS_WIDTH + 220 : CANVAS_WIDTH }}>
      {/* Toolbar */}
      <div
        className="mb-2 overflow-hidden rounded-lg border"
        style={{ backgroundColor: BG, borderColor: ACCENT, color: "#eee" }}
      >
        {/* Row 1: Layer, Brush, Trace, Undo, Clear */}
        <div className="flex flex-wrap items-center gap-2 p-2">
          <div className="flex items-center gap-2">
            <Badge
              variant="secondary"
              className="shrink-0 border"
              style={{
                backgroundColor: "transparent",
                borderColor: ACCENT,
                color: ACCENT,
              }}
            >
              <Layers className="mr-1 h-3 w-3" style={{ color: ACCENT }} />
              Layer
            </Badge>
            <Button
              size="sm"
              variant={activeLayer === "line" ? "default" : "outline"}
              className={activeLayer === "line" ? "text-[#11111b]" : ""}
              style={
                activeLayer === "line"
                  ? { backgroundColor: ACCENT }
                  : { borderColor: ACCENT, color: ACCENT, backgroundColor: "transparent" }
              }
              onClick={() => setActiveLayer("line")}
              disabled={isGenerating}
            >
              Line
            </Button>
            <Button
              size="sm"
              variant={activeLayer === "mask" ? "default" : "outline"}
              className={activeLayer === "mask" ? "text-[#11111b]" : ""}
              style={
                activeLayer === "mask"
                  ? { backgroundColor: ACCENT }
                  : { borderColor: ACCENT, color: ACCENT, backgroundColor: "transparent" }
              }
              onClick={() => setActiveLayer("mask")}
              disabled={isGenerating}
            >
              Mask
            </Button>
          </div>

          <Separator
            orientation="vertical"
            className="mx-1 hidden h-6 sm:block"
            style={{ backgroundColor: ACCENT }}
          />

          <div className="flex items-center gap-2">
            <Brush className="h-4 w-4 shrink-0" style={{ color: ACCENT }} />
            <Slider
              className="w-24 sm:w-32"
              min={1} max={24} step={1}
              value={[brushSize]}
              onValueChange={(v) => setBrushSize(v?.[0] ?? 1)}
              disabled={isGenerating}
            />
            <span className="text-xs tabular-nums" style={{ color: "#ccc" }}>
              {brushSize}px
            </span>
          </div>

          <div className="ml-auto flex items-center gap-1.5">
            <Button
              size="sm" variant="outline"
              className="h-7 px-2 text-xs"
              style={{ borderColor: ACCENT, color: ACCENT, backgroundColor: "transparent" }}
              onClick={undo}
              disabled={isGenerating}
            >
              <Undo2 className="mr-1 h-3.5 w-3.5" />
              Undo
            </Button>
            <Button
              size="sm" variant="outline"
              className="h-7 px-2 text-xs"
              style={{ borderColor: ACCENT, color: ACCENT, backgroundColor: "transparent" }}
              onClick={clearLayer}
              disabled={isGenerating}
            >
              <Eraser className="mr-1 h-3.5 w-3.5" />
              Clear
            </Button>
          </div>
        </div>

        {/* Row 2: Action buttons */}
        <div
          className="flex flex-wrap items-center gap-2 border-t px-2 py-1.5"
          style={{ borderColor: ACCENT + "33" }}
        >
          <Button
            size="sm"
            className="h-7 text-xs"
            style={{ backgroundColor: ACCENT, color: BG }}
            onClick={postSearch}
            disabled={isGenerating}
          >
            <Search className="mr-1 h-3.5 w-3.5" />
            Search
          </Button>
          <Button
            size="sm" variant="outline"
            className="h-7 text-xs"
            style={{
              borderColor: externalSelectedIds.length ? ACCENT : "#444",
              color: externalSelectedIds.length ? ACCENT : "#666",
              backgroundColor: "transparent",
            }}
            onClick={() => emitCustomizeFromSketch([], 4)}
            disabled={isGenerating || !externalSelectedIds.length}
            title={externalSelectedIds.length ? "Generate with Style + Sketch" : "Select a result first"}
          >
            <WandSparkles className="mr-1 h-3.5 w-3.5" />
            Style+Sketch
          </Button>
          <Button
            size="sm" variant="outline"
            className="h-7 text-xs"
            style={{
              borderColor: externalSelectedIds.length ? ACCENT : "#444",
              color: externalSelectedIds.length ? ACCENT : "#666",
              backgroundColor: "transparent",
            }}
            onClick={() => emitSubjectFromSketch([], 1)}
            disabled={isGenerating || !externalSelectedIds.length}
            title={externalSelectedIds.length ? "Generate with Subject + Sketch" : "Select a result first"}
          >
            <WandSparkles className="mr-1 h-3.5 w-3.5" />
            Subject+Sketch
          </Button>
        </div>
      </div>

      {/* Style tag picker (up to 2) */}
      <div
        className="mb-2 rounded-lg border p-2"
        style={{ borderColor: ACCENT, background: "#0b0b10", color: "#ddd" }}
      >
        <div className="flex items-center gap-2 flex-wrap">
          <strong>Style tags:</strong>
          <span className="text-xs opacity-70">
            choose up to {MAX_STYLE_TAGS}
          </span>
          <div className="flex flex-wrap gap-2 ml-2">
            {availableStyleTags.map((t) => {
              const sel = styleTags.includes(t)
              return (
                <button
                  key={t}
                  onClick={() => !isGenerating && toggleStyleTag(t)}
                  aria-pressed={sel}
                  disabled={isGenerating}
                  title={t.replace(/_/g, " ")}
                  className={[
                    "px-2 py-1 rounded-full border text-xs",
                    "transition-all duration-200 ease-out",
                    isGenerating
                      ? "opacity-60 cursor-not-allowed"
                      : "hover:opacity-90 active:scale-95",
                  ].join(" ")}
                  style={{
                    borderColor: ACCENT,
                    backgroundColor: sel ? ACCENT : "transparent",
                    color: sel ? "#11111b" : ACCENT,
                    boxShadow: sel
                      ? "0 0 0 1px rgba(243,139,168,0.25), 0 6px 12px rgba(243,139,168,0.15)"
                      : "none",
                    transition:
                      "background-color 180ms ease, color 180ms ease, box-shadow 180ms ease, transform 100ms ease",
                  }}
                >
                  {t.replace(/_/g, " ")}
                </button>
              )
            })}
          </div>
          <span className="ml-auto text-xs opacity-70">
            {styleTags.length}/{MAX_STYLE_TAGS} selected
          </span>
        </div>
      </div>

      {/* Canvas + Trace panel row */}
      <div className="flex gap-3 items-start">
        {/* Canvas stage */}
        <div
          className="relative overflow-hidden rounded-lg border shrink-0"
          style={{
            width: CANVAS_WIDTH,
            height: CANVAS_HEIGHT,
            backgroundColor: BG,
            borderColor: ACCENT,
          }}
        >
          <canvas ref={maskRef} className="absolute inset-0" />
          <canvas ref={lineRef} className="absolute inset-0" />

          {/* Trace image overlay — draggable */}
          {traceImageUrl && traceVisible && (
            <img
              src={traceImageUrl}
              alt="Trace layer"
              draggable={false}
              style={{
                position: "absolute",
                left: tracePos.x,
                top: tracePos.y,
                width: CANVAS_WIDTH * traceScale,
                height: CANVAS_HEIGHT * traceScale,
                objectFit: "contain",
                opacity: traceOpacity,
                zIndex: 4,
                cursor: "move",
                pointerEvents: "auto",
                userSelect: "none",
              }}
              onMouseDown={(e) => {
                e.preventDefault()
                traceDragRef.current = {
                  startX: e.clientX, startY: e.clientY,
                  origX: tracePos.x, origY: tracePos.y,
                }
                const onMove = (ev: MouseEvent) => {
                  if (!traceDragRef.current) return
                  setTracePos({
                    x: traceDragRef.current.origX + (ev.clientX - traceDragRef.current.startX),
                    y: traceDragRef.current.origY + (ev.clientY - traceDragRef.current.startY),
                  })
                }
                const onUp = () => {
                  traceDragRef.current = null
                  window.removeEventListener("mousemove", onMove)
                  window.removeEventListener("mouseup", onUp)
                }
                window.addEventListener("mousemove", onMove)
                window.addEventListener("mouseup", onUp)
              }}
            />
          )}

          {/* Low-opacity skeleton overlay while generating */}
          {isGenerating && (
            <div
              className="absolute inset-0 pointer-events-none flex items-center justify-center animate-pulse"
              style={{ backgroundColor: ACCENT, opacity: 0.18, zIndex: 5 }}
            >
              <div
                className="rounded-md px-3 py-1 text-xs font-medium"
                style={{
                  backgroundColor: "#ffffff",
                  color: BG,
                  opacity: 0.85,
                }}
              >
                Generating...
              </div>
            </div>
          )}
        </div>

        {/* Trace image side panel */}
        {traceImageUrl && (
          <div
            className="flex w-52 shrink-0 flex-col gap-3 rounded-lg border p-3"
            style={{ borderColor: ACCENT, background: "#0b0b10", color: "#cdd6f4" }}
          >
            <div className="flex items-center justify-between">
              <span className="text-sm font-medium" style={{ color: ACCENT }}>
                <ImageIcon className="mr-1.5 inline h-4 w-4" />
                Trace
              </span>
              <button
                className="flex h-6 w-6 items-center justify-center rounded transition-colors hover:opacity-80"
                style={{ color: "#6c7086" }}
                onClick={clearTrace}
                title="Remove trace"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            {/* Thumbnail */}
            <div
              className="overflow-hidden rounded border"
              style={{ borderColor: "#2a2a31" }}
            >
              <img
                src={traceImageUrl}
                alt="Trace preview"
                className="block w-full object-contain"
                style={{ maxHeight: 120, opacity: traceVisible ? 1 : 0.3 }}
              />
            </div>

            {/* Opacity */}
            <div className="flex flex-col gap-1.5">
              <div className="flex items-center justify-between">
                <span className="text-xs" style={{ color: "#a6adc8" }}>Opacity</span>
                <span className="text-xs tabular-nums" style={{ color: "#6c7086" }}>
                  {Math.round(traceOpacity * 100)}%
                </span>
              </div>
              <Slider
                min={0} max={1} step={0.05}
                value={[traceOpacity]}
                onValueChange={(v) => setTraceOpacity(v?.[0] ?? 0.3)}
              />
            </div>

            {/* Scale */}
            <div className="flex flex-col gap-1.5">
              <div className="flex items-center justify-between">
                <span className="text-xs" style={{ color: "#a6adc8" }}>
                  <ZoomIn className="mr-1 inline h-3 w-3" />
                  Scale
                </span>
                <span className="text-xs tabular-nums" style={{ color: "#6c7086" }}>
                  {Math.round(traceScale * 100)}%
                </span>
              </div>
              <Slider
                min={0.1} max={3} step={0.05}
                value={[traceScale]}
                onValueChange={(v) => setTraceScale(v?.[0] ?? 1.0)}
              />
            </div>

            <Separator style={{ backgroundColor: "#2a2a31" }} />

            {/* Toggle visibility */}
            <Button
              size="sm"
              variant="outline"
              className="w-full justify-start gap-2 text-xs"
              style={{
                borderColor: traceVisible ? ACCENT : "#2a2a31",
                color: traceVisible ? ACCENT : "#6c7086",
                backgroundColor: "transparent",
              }}
              onClick={() => setTraceVisible((v) => !v)}
            >
              {traceVisible ? <Eye className="h-3.5 w-3.5" /> : <EyeOff className="h-3.5 w-3.5" />}
              {traceVisible ? "Hide Trace" : "Show Trace"}
            </Button>

            {/* Remove */}
            <Button
              size="sm"
              variant="outline"
              className="w-full justify-start gap-2 text-xs"
              style={{
                borderColor: "#2a2a31",
                color: "#a6adc8",
                backgroundColor: "transparent",
              }}
              onClick={clearTrace}
            >
              <Trash2 className="h-3.5 w-3.5" />
              Remove Trace
            </Button>
          </div>
        )}
      </div>

      {/* Generated image pane */}
      {generatedImageUrl && (
        <div
          className="mt-3 rounded-lg border p-4"
          style={{ borderColor: ACCENT, background: "#0b0b10" }}
        >
          <div
            className="mb-3 flex items-center justify-between"
            style={{ color: "#ddd" }}
          >
            <strong>Generated Image</strong>
            <div className="flex items-center gap-2">
              <Button
                size="sm"
                variant="outline"
                style={{
                  borderColor: ACCENT,
                  color: ACCENT,
                  backgroundColor: "transparent",
                }}
                onClick={downloadGeneratedImage}
              >
                <Download className="mr-1 h-4 w-4" />
                Download
              </Button>
              <Button
                size="sm"
                variant="outline"
                style={{
                  borderColor: ACCENT,
                  color: ACCENT,
                  backgroundColor: "transparent",
                }}
                onClick={() => {
                  if (generatedImageUrl) {
                    setTraceImageFromUrl(generatedImageUrl)
                  }
                }}
              >
                <ImageIcon className="mr-1 h-4 w-4" />
                Use as Trace Layer
              </Button>
              <Button
                size="sm"
                variant="outline"
                style={{
                  borderColor: ACCENT,
                  color: ACCENT,
                  backgroundColor: "transparent",
                }}
                onClick={() => setGeneratedImageUrl(null)}
              >
                <X className="mr-1 h-4 w-4" />
                Dismiss
              </Button>
            </div>
          </div>
          <div className="flex justify-center">
            <img
              src={generatedImageUrl}
              alt="Generated result"
              className="rounded-md"
              style={{
                maxWidth: Math.min(CANVAS_WIDTH, 600),
                maxHeight: 400,
                objectFit: "contain",
                border: `1px solid ${ACCENT}`,
              }}
            />
          </div>
        </div>
      )}

      <p className="mt-2 text-xs" style={{ color: "#bbb" }}>
        Tip: Draw on{" "}
        <span style={{ color: ACCENT, fontWeight: 600 }}>Line</span>. Paint
        regions on{" "}
        <span style={{ color: ACCENT, fontWeight: 600 }}>Mask</span> for
        edits. For promptless generation, choose up to {MAX_STYLE_TAGS} style
        tags and click{" "}
        <span style={{ color: ACCENT, fontWeight: 600 }}>Generate</span>.
      </p>
    </div>
  )
}

const FabricSketchPad = forwardRef(FabricSketchPadImpl)
export default FabricSketchPad
