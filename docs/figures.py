"""Draws the figures of the documentation.

    python docs/figures.py            writes docs/img/*.svg, and docs/en/img/*.svg for the figures in ENGLISH
    python docs/figures.py --jsx DIR  writes the same drawings as modules for a Claude Doc

Every figure is 480 units wide, so its text stays readable on a phone.
"""
from __future__ import annotations

import contextlib
import os
import sys
from html import escape

WIDTH = 480
FONT = "'Noto Sans TC','Noto Sans CJK TC','PingFang TC','Microsoft JhengHei',sans-serif"
COLORS = {"ink": "#1b2a4a", "quiet": "#56627f", "edge": "#8a94ad", "grid": "#d5dae8", "accent": "#5b6fd0",
          "gold": "#c08a1e", "good": "#2f8a57", "bad": "#c0442e", "paper": "#ffffff"}
TOKENS = {"ink": "var(--cds-text-primary)", "quiet": "var(--cds-text-secondary)", "edge": "var(--cds-chart-axis)",
          "grid": "var(--cds-chart-grid)", "accent": "var(--cds-chart-categorical-1)",
          "gold": "var(--cds-chart-categorical-2)", "good": "var(--cds-chart-status-good)",
          "bad": "var(--cds-chart-status-critical)"}


class Figure:

    def __init__(self, name: str, title: str, height: int):
        self.name, self.title, self.height = name, title, height
        self.parts: list[tuple] = []
        self.ids: set[str] = set()
        self.text("title", title, 16, 28, size=16, bold=True)

    def text(self, key: str, words: str, x: float, y: float, size: float = 13, bold: bool = False, tone: str = "ink",
             anchor: str = "start") -> None:
        assert key not in self.ids, key
        self.ids.add(key)
        self.parts.append(("text", key, words, x, y, size, bold, tone, anchor))

    def lines(self, key: str, rows: list[str], x: float, y: float, size: float = 13, tone: str = "quiet",
              step: float = 19, anchor: str = "start") -> None:
        for index, row in enumerate(rows):
            self.text(f"{key}-{index + 1}", row, x, y + index * step, size, tone=tone, anchor=anchor)

    def box(self, x: float, y: float, w: float, h: float, tone: str = "edge", fill: float = 0.0, width: float = 1.25,
            radius: float = 8, dash: bool = False) -> None:
        self.parts.append(("box", x, y, w, h, tone, fill, width, radius, dash))

    def path(self, d: str, tone: str = "edge", arrow: bool = False, dash: bool = False, width: float = 1.25) -> None:
        self.parts.append(("path", d, tone, arrow, dash, width))

    @contextlib.contextmanager
    def group(self, name: str):
        self.parts.append(("open", name))
        yield
        self.parts.append(("close",))

    # --- output --------------------------------------------------------------------------------------------------

    def _arrows(self) -> list[str]:
        return sorted({part[2] for part in self.parts if part[0] == "path" and part[3]})

    def svg(self) -> str:
        out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {self.height}" role="img" '
               f'aria-label="{escape(self.title)}" font-family="{FONT}">',
               f'<rect width="{WIDTH}" height="{self.height}" rx="10" fill="{COLORS["paper"]}"/>', "<defs>"]
        for tone in self._arrows():
            out.append(f'<marker id="{tone}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
                       f'orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{COLORS[tone]}"/></marker>')
        out.append("</defs>")
        for kind, *part in self.parts:
            if kind == "text":
                key, words, x, y, size, bold, tone, anchor = part
                out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{600 if bold else 400}" '
                           f'text-anchor="{anchor}" fill="{COLORS[tone]}">{escape(words)}</text>')
            elif kind == "box":
                x, y, w, h, tone, fill, width, radius, dash = part
                out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" '
                           f'fill="{COLORS[tone] if fill else "none"}" fill-opacity="{fill or 1}" '
                           f'stroke="{COLORS[tone]}" stroke-width="{width}"'
                           + (' stroke-dasharray="5 4"' if dash else "") + "/>")
            elif kind == "path":
                d, tone, arrow, dash, width = part
                out.append(f'<path d="{d}" fill="none" stroke="{COLORS[tone]}" stroke-width="{width}"'
                           + (f' marker-end="url(#{tone})"' if arrow else "")
                           + (' stroke-dasharray="5 4"' if dash else "") + "/>")
        out.append("</svg>")
        return "\n".join(out) + "\n"

    def jsx(self) -> str:
        """One line, single quotes only, colours as theme tokens, every text with an id of its own."""
        def quote(words: str) -> str:
            assert not set(words) & set("{}<>'"), words
            return words

        def number(value: float) -> str:
            return f"{value:g}"

        names = {"ink": "i", "quiet": "q", "edge": "e", "grid": "g", "accent": "a", "gold": "o", "good": "k", "bad": "r"}
        used = {tone for part in self.parts for tone in part if tone in names} | {"edge"}
        constants = ", ".join(f"{names[tone]} = '{TOKENS[tone]}'" for tone in names if tone in used)
        helpers = []
        if any(part[0] == "box" for part in self.parts):
            helpers.append("b = (x, y, w, h, c, f, s, n, d) => <rect x={x} y={y} width={w} height={h} rx={n || 8} "
                           "fill={f ? c : 'none'} fillOpacity={f || 1} stroke={c} strokeWidth={s || 1.25} "
                           "strokeDasharray={d ? '5 4' : 'none'}/>")
        out = [f"<svg viewBox='0 0 {WIDTH} {self.height}' role='img' aria-label='{quote(self.title)}' fontSize='13'>"]
        if self._arrows():
            out.append("<defs>")
            for tone in self._arrows():
                out.append(f"<marker id='{self.name}-{tone}' viewBox='0 0 10 10' refX='9' refY='5' markerWidth='7' "
                           f"markerHeight='7' orient='auto-start-reverse'><path d='M0 0L10 5L0 10z' "
                           f"fill={{{names[tone]}}}/></marker>")
            out.append("</defs>")
        for kind, *part in self.parts:
            if kind == "open":
                out.append(f"<g data-claude-anchor='{part[0]}'>")
            elif kind == "close":
                out.append("</g>")
            elif kind == "text":
                key, words, x, y, size, bold, tone, anchor = part
                extra = "" if size == 13 else f" fontSize='{number(size)}'"
                extra += " fontWeight='600'" if bold else ""
                extra += f" textAnchor='{anchor}'" if anchor != "start" else ""
                out.append(f"<text data-claude-text-id='{key}' x='{number(x)}' y='{number(y)}'{extra} "
                           f"fill={{{names[tone]}}}>{quote(words)}</text>")
            elif kind == "box":
                x, y, w, h, tone, fill, width, radius, dash = part
                values = [number(x), number(y), number(w), number(h), names[tone], number(fill),
                          number(width if width != 1.25 else 0), number(radius if radius != 8 else 0), "1" if dash else "0"]
                while values[-1] == "0":
                    values.pop()
                out.append(f"{{b({', '.join(values)})}}")
            else:
                d, tone, arrow, dash, width = part
                out.append(f"<path d='{d}' fill='none' stroke={{{names[tone]}}} strokeWidth='{number(width)}'"
                           + (f" markerEnd='url(#{self.name}-{tone})'" if arrow else "")
                           + (" strokeDasharray='5 4'" if dash else "") + "/>")
        return f"export default () => {{ const {', '.join([constants, *helpers])}; return {''.join(out)}</svg>; }};"


# --- the figures -----------------------------------------------------------------------------------------------------


def overview() -> Figure:
    f = Figure("overview", "一個請求經過三層程序，每張卡一個 worker", 560)
    with f.group("client"):
        f.box(120, 48, 240, 40)
        f.text("client", "用戶端：LiteLLM、OpenAI SDK", 240, 73, anchor="middle")
    f.path("M240 88V120", arrow=True)
    f.text("http", "HTTP / SSE 串流", 252, 109, tone="quiet")
    with f.group("api"):
        f.box(16, 124, 448, 112)
        f.text("api-name", "API 程序", 32, 150, 15, True)
        f.lines("api", ["把文字切成 token、套聊天範本、檢查參數", "把 token 還原成文字、判斷停止字串",
                        "拆出思考內容與工具呼叫、累計監控指標"], 32, 174)
    f.path("M190 236V276", arrow=True)
    f.path("M290 276V236", arrow=True)
    f.text("down", "新請求、取消", 180, 262, tone="quiet", anchor="end")
    f.text("up", "產生的 token", 302, 262, tone="quiet")
    with f.group("engine"):
        f.box(16, 280, 448, 112, "accent", 0.1, 2)
        f.text("engine-name", "引擎程序", 32, 306, 15, True)
        f.lines("engine", ["排程：每一步決定誰做 prefill、誰做 decode", "管理 KV 區塊、prefix cache、滿了就先讓位",
                           "把整步計畫一次送給所有卡"], 32, 330)
    f.path("M240 392V432", arrow=True)
    f.text("plan", "步驟計畫（純整數陣列）", 252, 418, tone="quiet")
    with f.group("cards"):
        for index in range(4):
            f.box(16 + index * 114, 436, 106, 64)
        f.text("card0", "卡 0", 69, 463, 14, True, anchor="middle")
        f.text("card1", "卡 1", 183, 463, 14, True, anchor="middle")
        f.text("card2", "卡 2", 297, 463, 14, True, anchor="middle")
        f.text("card3", "卡 3", 411, 463, 14, True, anchor="middle")
        f.text("card0-role", "1/4 模型＋取樣", 69, 484, tone="quiet", anchor="middle")
        f.text("card1-role", "1/4 模型", 183, 484, tone="quiet", anchor="middle")
        f.text("card2-role", "1/4 模型", 297, 484, tone="quiet", anchor="middle")
        f.text("card3-role", "1/4 模型", 411, 484, tone="quiet", anchor="middle")
    with f.group("hccl"):
        f.path("M69 500V518H411V500", "gold", width=2)
        f.path("M183 500V518M297 500V518", "gold", width=2)
        f.text("hccl", "HCCL：每層把各卡算的一部分加總", 240, 540, tone="quiet", anchor="middle")
    return f


def batching() -> Figure:
    f = Figure("batching", "連續批次：有人答完，位子馬上給下一位", 460)
    cell, left = 24, 62
    fixed = [[("A", 0, 4)], [("B", 0, 10)], [("C", 0, 6)], [("D", 0, 3)]]
    flowing = [[("A", 0, 4), ("E", 4, 7)], [("B", 0, 10), ("I", 10, 6)], [("C", 0, 6), ("G", 6, 9)],
               [("D", 0, 3), ("F", 3, 5), ("H", 8, 8)]]
    tones = dict(zip("ABCDEFGHI", ["accent", "accent", "accent", "accent", "gold", "gold", "gold", "gold", "gold"]))

    def chart(rows: list, y0: int, idle_until: int, name: str) -> None:
        for row, jobs in enumerate(rows):
            y = y0 + row * 34
            f.text(f"{name}-slot{row + 1}", f"位子 {row + 1}", 16, y + 17, 12, tone="quiet")
            end = 0
            for job, start, length in jobs:
                f.box(left + start * cell, y, length * cell - 3, 26, tones[job], 0.22, 1, 4)
                f.text(f"{name}-{job}", job, left + (start + length / 2) * cell - 2, y + 17.5, 13, True, anchor="middle")
                end = start + length
            if idle_until > end:
                f.box(left + end * cell, y, (idle_until - end) * cell - 3, 26, "grid", 0, 1, 4, True)

    with f.group("static"):
        f.text("static", "固定批次：最慢的 B 沒答完，其他位子只能空等", 16, 58, 14, True)
        chart(fixed, 72, 10, "s")
    with f.group("continuous"):
        f.text("continuous", "連續批次：每一步都重新分配位子", 16, 248, 14, True)
        chart(flowing, 262, 16, "c")
    f.path(f"M{left} 412H452", arrow=True)
    f.text("time", "時間（每格一步，每步每人多一個 token）", left, 432, 12, tone="quiet")
    f.text("legend", "虛線框＝空著的位子。同樣的時間，下面多服務了五個請求。", 16, 452, 12, tone="quiet")
    return f


def paged() -> Figure:
    f = Figure("paged", "KV cache 切成小區塊，用多少借多少", 500)
    f.text("seq-a", "請求 A（300 token）", 16, 62, 13, True)
    f.text("seq-b", "請求 B（200 token）", 16, 122, 13, True)
    blocks_a, blocks_b = (5, 9, 2), (5, 7)
    with f.group("table"):
        for index, block in enumerate(blocks_a):
            f.box(176 + index * 98, 42, 90, 32, "accent", 0.18 if index else 0.0, 1.25, 6)
        for index, block in enumerate(blocks_b):
            f.box(176 + index * 98, 102, 90, 32, "gold", 0.2 if index else 0.0, 1.25, 6)
        f.box(176, 42, 90, 32, "good", 0.22, 1.5, 6)
        f.box(176, 102, 90, 32, "good", 0.22, 1.5, 6)
        f.text("a1", "區塊 5", 221, 63, anchor="middle")
        f.text("a2", "區塊 9", 319, 63, anchor="middle")
        f.text("a3", "區塊 2", 417, 63, anchor="middle")
        f.text("b1", "區塊 5", 221, 123, anchor="middle")
        f.text("b2", "區塊 7", 319, 123, anchor="middle")
    f.path("M221 74V102", "good", width=2)
    f.text("shared", "開頭 128 個 token 相同，共用同一塊", 236, 93, 12, tone="quiet")
    with f.group("pool"):
        f.text("pool", "卡上的 KV 記憶體（每塊 128 個 token）", 16, 176, 13, True)
        used = {5: ("good", 0.22), 9: ("accent", 0.18), 2: ("accent", 0.18), 7: ("gold", 0.2)}
        for block in range(1, 11):
            x, y = 16 + (block - 1) % 5 * 90, 190 + (block - 1) // 5 * 44
            tone, fill = used.get(block, ("grid", 0))
            f.box(x, y, 82, 36, tone, fill, 1.25, 6, block not in used)
        for block, x, y in ((1, 57, 213), (2, 147, 213), (3, 237, 213), (4, 327, 213), (5, 417, 213), (6, 57, 257),
                            (7, 147, 257), (8, 237, 257), (9, 327, 257), (10, 417, 257)):
            f.text(f"p{block}", str(block), x, y, tone="ink" if block in used else "quiet", anchor="middle")
    f.path("M240 276V312", arrow=True)
    f.text("next", "decode 一步", 252, 299, 12, tone="quiet")
    with f.group("flat"):
        f.text("flat", "把要讀的區塊排成一長條，一次讀完", 16, 336, 13, True)
        for index, (tone, fill) in enumerate((("good", 0.22), ("accent", 0.18), ("accent", 0.18), ("good", 0.22),
                                              ("gold", 0.2))):
            f.box(16 + index * 90, 350, 82, 36, tone, fill, 1.25, 6)
        f.text("f1", "A：5", 57, 373, anchor="middle")
        f.text("f2", "A：9", 147, 373, anchor="middle")
        f.text("f3", "A：2", 237, 373, anchor="middle")
        f.text("f4", "B：5", 327, 373, anchor="middle")
        f.text("f5", "B：7", 417, 373, anchor="middle")
    f.lines("why", ["每塊先各自算 softmax，再依請求合併成完整結果。", "工作量只跟「用到幾塊」有關，跟最長的那個請求無關，",
                    "所以長短請求可以混在同一批。"], 16, 416)
    f.text("free", "虛線框＝還沒借出去的區塊", 16, 484, 12, tone="quiet")
    return f


def overlap() -> Figure:
    f = Figure("overlap", "重疊排程：卡在算的時候，主機先備好下一步", 400)

    def lane(y: int, key: str, name: str) -> None:
        f.text(key, name, 16, y + 19, 13, tone="quiet")

    with f.group("lockstep"):
        f.text("lockstep", "一步一步來：卡要等主機", 16, 60, 14, True)
        lane(72, "l-host", "主機")
        lane(112, "l-card", "卡")
        for index in range(3):
            x = 62 + index * 134
            f.box(x, 72, 40, 28, "gold", 0.25, 1, 4)
            f.box(x + 42, 112, 88, 28, "accent", 0.2, 1, 4)
            if index:
                f.box(x, 112, 40, 28, "bad", 0.0, 1, 4, True)
        f.text("l1", "備 1", 82, 91, 12, anchor="middle")
        f.text("l2", "備 2", 216, 91, 12, anchor="middle")
        f.text("l3", "備 3", 350, 91, 12, anchor="middle")
        f.text("c1", "算 1", 148, 131, 12, anchor="middle")
        f.text("c2", "算 2", 282, 131, 12, anchor="middle")
        f.text("c3", "算 3", 416, 131, 12, anchor="middle")
        f.text("idle", "紅色虛線＝卡閒著", 62, 162, 12, tone="quiet")
    with f.group("overlapped"):
        f.text("overlapped", "重疊排程：卡一步接一步", 16, 202, 14, True)
        lane(214, "o-host", "主機")
        lane(254, "o-card", "卡")
        for index in range(4):
            f.box(62 + index * 90 - (0 if index < 2 else 0) - (48 if index else 0), 214, 40, 28, "gold", 0.25, 1, 4)
        for index in range(4):
            f.box(104 + index * 90, 254, 88, 28, "accent", 0.2, 1, 4)
        f.text("h1", "備 1", 82, 233, 12, anchor="middle")
        f.text("h2", "備 2", 124, 233, 12, anchor="middle")
        f.text("h3", "備 3", 214, 233, 12, anchor="middle")
        f.text("h4", "備 4", 304, 233, 12, anchor="middle")
        f.text("d1", "算 1", 148, 273, 12, anchor="middle")
        f.text("d2", "算 2", 238, 273, 12, anchor="middle")
        f.text("d3", "算 3", 328, 273, 12, anchor="middle")
        f.text("d4", "算 4", 418, 273, 12, anchor="middle")
    f.path("M62 300H464", arrow=True)
    f.text("time", "時間", 62, 318, 12, tone="quiet")
    f.lines("how", ["備第 2 步時，第 1 步的 token 還沒回到主機。做法是在卡上留", "一塊「token 看板」：第 1 步把結果寫上去，"
                    "第 2 步直接從卡上讀，", "主機只要說「讀看板第幾格」就好。"], 16, 346, 12.5, step=18)
    return f


def buckets() -> Figure:
    f = Figure("buckets", "長度補到固定尺寸，上線後就不用再編譯", 366)
    sizes = [128, 256, 384, 512, 640, 768, 896, 1024, 1280, 1536, 1920, 2304, 2816, 3456, 4096]
    left, right = 24, 456

    def x_of(tokens: float) -> float:
        return round(left + tokens / 4096 * (right - left), 1)

    with f.group("ruler"):
        f.text("ruler", "開機時編好的 15 種 prefill 長度（token）", 16, 58, 13, True)
        f.path(f"M{left} 92H{right}")
        for size in sizes:
            f.path(f"M{x_of(size)} 84V100", "accent", width=2)
        f.text("r128", "128", x_of(128), 118, 11.5, tone="quiet", anchor="middle")
        f.text("r1024", "1024", x_of(1024), 118, 11.5, tone="quiet", anchor="middle")
        f.text("r2304", "2304", x_of(2304), 118, 11.5, tone="quiet", anchor="middle")
        f.text("r4096", "4096", x_of(4096), 118, 11.5, tone="quiet", anchor="middle")
        f.text("spacing", "相鄰尺寸最多差 25%，短的部分每 128 一格", 16, 142, 12, tone="quiet")

    def example(key: str, tokens: int, size: int, y: int, words: str) -> None:
        with f.group(key):
            f.box(left, y, x_of(tokens) - left, 26, "accent", 0.25, 1, 3)
            f.box(x_of(tokens), y, x_of(size) - x_of(tokens), 26, "gold", 0.0, 1, 3, True)
            f.text(key, words, left, y + 44, 12.5, tone="quiet")

    example("short", 900, 1024, 164, "900 token 用 1024 這一格，補 124")
    example("middle", 2000, 2304, 224, "2000 token 用 2304 這一格，補 304")
    example("long", 4096, 4096, 284, "超過 4096 的切成幾段，只有最後一段需要補")
    f.text("legend", "藍＝真正的 token，虛線＝補上去、算完就丟的部分", 16, 352, 12, tone="quiet")
    return f


def selfcheck() -> Figure:
    f = Figure("selfcheck", "開機自檢：融合運算不可信，就換回一般寫法", 392)
    with f.group("kernel"):
        f.box(120, 48, 240, 44)
        f.text("kernel", "一個 Gaudi 融合運算", 240, 75, 14, True, anchor="middle")
    f.path("M180 92V120H128V136", arrow=True)
    f.path("M300 92V120H352V136", arrow=True)
    with f.group("card"):
        f.box(24, 140, 208, 60, "accent", 0.12, 2)
        f.text("card", "在這張卡上跑", 128, 165, 14, True, anchor="middle")
        f.text("card-how", "BF16，走正式的編譯路徑", 128, 186, 12, tone="quiet", anchor="middle")
    with f.group("host"):
        f.box(248, 140, 208, 60)
        f.text("host", "在主機上跑", 352, 165, 14, True, anchor="middle")
        f.text("host-how", "FP32，一般 PyTorch 寫法", 352, 186, 12, tone="quiet", anchor="middle")
    f.path("M128 200V224H240V240", arrow=True)
    f.path("M352 200V224H240")
    with f.group("compare"):
        f.box(120, 244, 240, 40)
        f.text("compare", "誤差在 2% 以內？（FP8 是 8%）", 240, 269, anchor="middle")
    f.path("M180 284V320", "good", True)
    f.path("M300 284V320", "bad", True)
    f.text("yes", "是", 164, 308, anchor="end")
    f.text("no", "不是，或根本跑不起來", 316, 308)
    with f.group("fused"):
        f.box(24, 324, 208, 48, "good", 0.12, 2)
        f.text("fused", "用融合運算：快", 128, 353, 14, True, anchor="middle")
    with f.group("plain"):
        f.box(248, 324, 208, 48, "bad", 0.08, 2)
        f.text("plain", "換成一般寫法：慢但正確", 352, 353, 14, True, anchor="middle")
    return f


def deploy() -> Figure:
    f = Figure("deploy", "部署順序：每一關過了才往下走", 612)
    steps = [("cards", "sagradactl cards", "列出每張卡的 index、module 與誰在用"),
             ("check", "sagradactl check", "檢查設定、驅動、模型檔、卡有沒有空；不改任何東西"),
             ("build", "sagradactl build", "在 Intel 官方映像上裝好引擎"),
             ("doctor", "sagradactl doctor", "上機驗收：運算比對、試跑小模型、多卡加總"),
             ("up", "sagradactl up", "啟動、等待就緒、自動問幾題確認")]
    for index, (key, command, words) in enumerate(steps):
        y = 48 + index * 88
        with f.group(key):
            main = key == "doctor"
            f.box(40, y, 400, 60, "accent" if main else "edge", 0.12 if main else 0.0, 2 if main else 1.25)
            f.parts.append(("text", key, command, 56, y + 25, 14, True, "ink", "start"))
            f.parts.append(("text", f"{key}-what", words, 56, y + 46, 12.5, False, "quiet", "start"))
        if index:
            f.path(f"M240 {y - 28}V{y - 4}", arrow=True)
    f.path("M140 460V496", "good", True)
    f.path("M340 460V496", "bad", True)
    f.text("ok", "都通過", 126, 483, 12.5, tone="quiet", anchor="end")
    f.text("fail", "失敗", 354, 483, 12.5, tone="quiet")
    with f.group("live"):
        f.box(24, 500, 208, 60, "good", 0.12, 2)
        f.text("live", "上線", 128, 525, 14, True, anchor="middle")
        f.text("live-what", "把這份設定記為「可用」", 128, 546, 12.5, tone="quiet", anchor="middle")
    with f.group("back"):
        f.box(248, 500, 208, 60, "bad", 0.08, 2)
        f.text("back", "sagradactl rollback", 352, 525, 14, True, anchor="middle")
        f.text("back-what", "回到上一份可用設定", 352, 546, 12.5, tone="quiet", anchor="middle")
    f.text("note", "整個過程只動自己的容器，不會碰其他服務。", 16, 594, 12.5, tone="quiet")
    return f


def modules() -> Figure:
    f = Figure("modules", "卡有兩種編號，多卡一定要看 module", 356)
    mapping = [(0, 5), (1, 4), (2, 7), (3, 6), (4, 2), (5, 1), (6, 0), (7, 3)]
    tones = {0: "accent", 1: "gold", 2: "good", 3: "bad"}
    with f.group("numbers"):
        f.text("index", "index", 16, 70, 13, tone="quiet")
        f.text("module", "module", 16, 118, 13, tone="quiet")
        for position, (index, module) in enumerate(mapping):
            x = 70 + position * 50
            f.box(x, 50, 42, 30, "grid", 0, 1.25, 6)
            f.box(x, 98, 42, 30, tones[module // 2], 0.22, 1.5, 6)
            f.path(f"M{x + 21} 80V98", "grid")
        for key, words, x, y in (("i0", "0", 91, 70), ("i1", "1", 141, 70), ("i2", "2", 191, 70), ("i3", "3", 241, 70),
                                 ("i4", "4", 291, 70), ("i5", "5", 341, 70), ("i6", "6", 391, 70), ("i7", "7", 441, 70),
                                 ("m5", "5", 91, 118), ("m4", "4", 141, 118), ("m7", "7", 191, 118),
                                 ("m6", "6", 241, 118), ("m2", "2", 291, 118), ("m1", "1", 341, 118),
                                 ("m0", "0", 391, 118), ("m3", "3", 441, 118)):
            f.text(key, words, x, y, 13, key.startswith("m"), anchor="middle")
    f.text("source", "對應關係取自 Intel 文件的範例，你的機器會不一樣", 16, 152, 12, tone="quiet")
    with f.group("pairs"):
        f.text("pairs", "兩張卡只能用同色的一組（module）", 16, 190, 13, True)
        for index in range(4):
            f.box(16 + index * 114, 202, 106, 34, tones[index], 0.22, 1.5, 6)
        f.text("pair0", "0 和 1", 69, 224, anchor="middle")
        f.text("pair1", "2 和 3", 183, 224, anchor="middle")
        f.text("pair2", "4 和 5", 297, 224, anchor="middle")
        f.text("pair3", "6 和 7", 411, 224, anchor="middle")
    f.text("quads", "四張卡：0 到 3，或 4 到 7。八張卡：全部。", 16, 262, 13)
    f.lines("why", ["index 重開機或重裝驅動後可能改變，module 不會。", "所以設定檔填 module，sagradactl 每次啟動再換算成 index，",
                    "容器開機時還會再核對一次，拿錯卡就不啟動。"], 16, 292, 12.5)
    return f


def watchdog() -> Figure:
    f = Figure("watchdog", "卡住不動時，服務自己發現、留下線索、重新開始", 448)
    steps = [("t0", "0 秒", "某張卡或編譯器停住", "請求沒有進度，但沒有任何錯誤訊息", "bad"),
             ("t60", "60 秒", "/health 改回 503 stalled", "負載平衡器可以先把流量轉走", "gold"),
             ("t300", "300 秒", "寫下每個程序停在哪一行", "之後查得出是哪張卡、卡在哪個運算", "gold"),
             ("kill", "接著", "結束引擎和所有卡的程序", "進行中的請求收到清楚的錯誤", "edge"),
             ("back", "自動", "Docker 重新啟動容器", "編好的圖還在，比第一次開機快", "good")]
    f.path("M118 62V424", "grid", width=2)
    for index, (key, when, what, why, tone) in enumerate(steps):
        y = 48 + index * 80
        with f.group(key):
            f.parts.append(("text", f"{key}-when", when, 100, y + 28, 13, True, "ink", "end"))
            f.box(112, y + 17, 12, 12, tone, 1.0, 1.25, 6)
            f.box(140, y, 324, 60, tone, 0.1, 1.5)
            f.parts.append(("text", f"{key}-what", what, 156, y + 25, 14, True, "ink", "start"))
            f.parts.append(("text", f"{key}-why", why, 156, y + 46, 12.5, False, "quiet", "start"))
    return f


# Two hours of mixed load (sagradactl soak, 12 clients, 26,716 requests): MB of host memory every ten minutes.
SOAK_API = [409, 420, 421, 421, 422, 423, 425, 425, 426, 428, 428, 428, 428]
SOAK_ENGINE = [435, 437, 437, 437, 437, 437, 437, 437, 437, 437, 439, 439, 439]


def memory() -> Figure:
    f = Figure("memory", "混合負載兩小時，主機記憶體後來不再增加", 300)

    def place(minute: float, size: float) -> tuple[float, float]:
        return 56 + minute * 2.8, 240 - (size - 400) * 4

    f.text("unit", "MB", 16, 56, 12, tone="quiet")
    for size in (400, 410, 420, 430, 440):
        x, y = place(0, size)
        f.path(f"M{x:g} {y:g}H392", "grid")
        f.text(f"y{size}", str(size), x - 8, y + 4, 12, tone="quiet", anchor="end")
    for minute, words in ((0, "0"), (30, "0.5"), (60, "1"), (90, "1.5"), (120, "2 小時")):
        f.text(f"x{minute}", words, place(minute, 400)[0], 260, 12, tone="quiet", anchor="middle")
    for key, name, values, tone in (("engine", "引擎", SOAK_ENGINE, "gold"), ("api", "API", SOAK_API, "accent")):
        with f.group(key):
            points = [place(index * 10, size) for index, size in enumerate(values)]
            f.path("M" + "L".join(f"{x:g} {y:g}" for x, y in points), tone, width=2.5)
            f.parts.append(("text", key, f"{name} {values[-1]}", 402, points[-1][1] + 4, 13, True, "ink", "start"))
    f.text("note", "26,716 個請求，0 個失敗；直軸從 400 MB 開始", 16, 286, 12.5, tone="quiet")
    return f


def latent() -> Figure:
    f = Figure("latent", "GLM-5：一個 token 只留一份壓縮筆記", 484)
    f.text("sub", "GLM-5.3 的一層，替一個 token 記下多少個數字", 16, 54, 12.5, tone="quiet")
    with f.group("sizes"):
        f.text("usual", "一般注意力", 16, 84, 13, True)
        f.box(116, 68, 288, 24, "edge", 0.35, 0, 4)
        f.text("usual-n", "32,768", 412, 85, 13, True)
        f.text("packed", "壓縮筆記", 16, 120, 13, True)
        f.box(116, 104, 5, 24, "accent", 1, 0, 2)
        f.text("packed-n", "576，約 57 分之一", 129, 121, 13, True)
    f.path("M16 146H464", "grid")
    f.text("two", "同一份筆記，兩種讀法，結果相同", 16, 174, 14, True)
    for name, x, tone, head, rows in (
            ("prefill", 16, "accent", "Prefill：把筆記展開", ("壓縮筆記", "展開成 64 個頭的 key 和 value", "融合注意力，一次算完")),
            ("decode", 248, "gold", "Decode：把問題壓縮", ("新 token 的 query", "換算到壓縮筆記的空間", "直接和筆記比，不用展開"))):
        with f.group(name):
            f.text(f"{name}-head", head, x, 204, 13, True)
            for index, row in enumerate(rows):
                y = 216 + index * 66
                f.box(x, y, 216, 44, tone, 0.12, 1.5)
                f.text(f"{name}-{index}", row, x + 108, y + 27, 13, anchor="middle")
                if index:
                    f.path(f"M{x + 108} {y - 22}V{y - 3}", tone, arrow=True)
    f.lines("why", ["長 prompt 展開一次就好，換來卡上最快的注意力指令。", "decode 每一步都要讀全部的筆記，不展開才不會塞滿記憶體頻寬。",
                    "多張卡時，頭分給各卡算，筆記每張卡都要有一份。"], 16, 424)
    return f


def sparse() -> Figure:
    f = Figure("sparse", "稀疏注意力：先挑出重點，再細看", 470)
    chosen = {1, 2, 5, 9, 10, 14, 17, 21, 22, 23}
    with f.group("context"):
        f.text("context", "前文的 token（GLM-5.3 最長 100 萬個）", 16, 62, 13, True)
        for index in range(24):
            f.box(16 + index * 18.8, 74, 15, 30, "edge", 0.18, 1, 3)
    f.path("M240 108V134", arrow=True)
    f.text("scoring", "小索引替每個 token 打分數", 252, 126, 12, tone="quiet")
    with f.group("scores"):
        heights = (20, 44, 38, 14, 22, 47, 12, 18, 26, 41, 35, 9, 24, 15, 43, 20, 11, 39, 17, 23, 13, 36, 45, 48)
        f.path("M16 172H464", "good", dash=True, width=1.5)
        for index, height in enumerate(heights):
            f.box(16 + index * 18.8, 200 - height, 15, height, "good" if index in chosen else "edge",
                  0.55 if index in chosen else 0.2, 0, 2)
        f.text("limit", "分數線：剛好留下 2,048 個", 16, 220, 12, tone="quiet")
    f.path("M240 232V256", arrow=True)
    with f.group("seen"):
        f.text("seen", "所有的頭只看留下來的", 16, 280, 13, True)
        for index in range(24):
            f.box(16 + index * 18.8, 292, 15, 30, "good" if index in chosen else "grid", 0.45 if index in chosen else 0, 1,
                  3, index not in chosen)
    f.lines("why", ["分數線用「對半切」找：取中間值、數有幾個超過、再切一半。只有", "比大小和加總，不用排序，也不會碰到卡上容易算錯的 int64。",
                    "GLM-5.3 每 4 層才打一次分數，其餘 3 層沿用上一次的選擇。", "前文不到 2,048 個 token 時，全部都看，不用打分數。"], 16, 352)
    f.text("intel", "Intel 的 vllm-gaudi 只在 decode 時挑選；Sagrada 讀 prompt 時也挑。", 16, 444, 12.5, tone="quiet")
    return f


def mxfp4() -> Figure:
    f = Figure("mxfp4", "MXFP4：32 個數字共用一個倍率", 432)
    with f.group("group"):
        f.text("group", "權重的一小組：32 個數字", 16, 62, 13, True)
        for index in range(32):
            f.box(16 + index % 16 * 22, 74 + index // 16 * 26, 19, 22, "accent", 0.18, 1, 3)
        f.text("bits", "每個 4 位元", 192, 146, 12, tone="quiet", anchor="middle")
        f.text("times", "×", 388, 104, 20, True, anchor="middle")
        f.box(408, 82, 56, 34, "gold", 0.25, 1.5, 5)
        f.text("scale", "倍率", 436, 104, 13, True, anchor="middle")
        f.text("scale-bits", "8 位元", 436, 134, 12, tone="quiet", anchor="middle")
    f.path("M16 166H464", "grid")
    f.text("weights", "GPT-OSS-120B 的權重有多大", 16, 194, 14, True)
    with f.group("sizes"):
        for index, (key, name, size, tone, words) in enumerate((
                ("bf16", "BF16", 234, "edge", "約 234 GB，2 張卡以上"), ("packed", "MXFP4", 65, "accent", "約 65 GB，1 張卡就夠"))):
            y = 212 + index * 44
            f.text(f"{key}-name", name, 16, y + 21, 13, True)
            f.box(76, y, size * 0.98, 32, tone, 0.35 if tone == "edge" else 0.8, 0, 4)
            f.text(f"{key}-size", words, max(84 + size * 0.98, 212), y + 21, 13)
        f.path("M201.4 206V300", "bad", dash=True, width=1.5)
        f.text("card", "一張 Gaudi 3：128 GB", 201.4, 318, 12, tone="bad", anchor="middle")
    f.lines("why", ["檔案本來就是這個格式。加上 --quantization mxfp4 就原封不動", "放進卡裡，由融合運算在相乘的同時解開，數值和解開後完全相同。",
                    "不加的話，載入時解成 BF16。"], 16, 356)
    f.text("note", "只有專家的權重用這個格式，其餘維持 BF16。", 16, 418, 12.5, tone="quiet")
    return f


FIGURES = (overview, batching, paged, overlap, buckets, selfcheck, deploy, modules, watchdog, memory, latent, sparse,
           mxfp4)

# The words of the figures that README.en.md shows. A label without a translation is an error.
ENGLISH = {
    overview: {
        "一個請求經過三層程序，每張卡一個 worker": "Three layers of processes, one worker per card",
        "用戶端：LiteLLM、OpenAI SDK": "Clients: LiteLLM, OpenAI SDK",
        "HTTP / SSE 串流": "HTTP / SSE streaming",
        "API 程序": "API process",
        "把文字切成 token、套聊天範本、檢查參數": "Tokenizes text, applies the chat template, checks parameters",
        "把 token 還原成文字、判斷停止字串": "Turns tokens back into text, detects stop strings",
        "拆出思考內容與工具呼叫、累計監控指標": "Separates reasoning and tool calls, collects metrics",
        "新請求、取消": "Requests, cancellations",
        "產生的 token": "Generated tokens",
        "引擎程序": "Engine process",
        "排程：每一步決定誰做 prefill、誰做 decode": "Schedules who does prefill and who does decode in each step",
        "管理 KV 區塊、prefix cache、滿了就先讓位": "Manages KV blocks and prefix cache, preempts when full",
        "把整步計畫一次送給所有卡": "Sends the plan of a whole step to all cards at once",
        "步驟計畫（純整數陣列）": "Step plan (plain integer arrays)",
        "卡 0": "Card 0", "卡 1": "Card 1", "卡 2": "Card 2", "卡 3": "Card 3",
        "1/4 模型＋取樣": "1/4 + sampling",
        "1/4 模型": "1/4 of model",
        "HCCL：每層把各卡算的一部分加總": "HCCL: adds up the parts from all cards in every layer",
    },
    deploy: {
        "部署順序：每一關過了才往下走": "Deployment order: each step must pass first",
        "列出每張卡的 index、module 與誰在用": "Lists the index, module and current user of each card",
        "檢查設定、驅動、模型檔、卡有沒有空；不改任何東西": "Checks settings, driver, model and cards; changes nothing",
        "在 Intel 官方映像上裝好引擎": "Installs the engine on top of Intel's official image",
        "上機驗收：運算比對、試跑小模型、多卡加總": "Tests on the card: operations, a small model, multi-card sums",
        "啟動、等待就緒、自動問幾題確認": "Starts, waits until ready, asks a few test questions",
        "都通過": "All passed",
        "失敗": "Failed",
        "上線": "Live",
        "把這份設定記為「可用」": "Saves these settings as good",
        "回到上一份可用設定": "Restores the last good settings",
        "整個過程只動自己的容器，不會碰其他服務。": "Only its own container is changed; other services are not touched.",
    },
}


def english(make) -> Figure:
    figure, words = make(), ENGLISH[make]
    figure.title = words[figure.title]
    figure.parts = [(*part[:2], part[2] if part[2].isascii() else words[part[2]], *part[3:]) if part[0] == "text" else part
                    for part in figure.parts]
    return figure


def main() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    if sys.argv[1:2] == ["--jsx"]:
        os.makedirs(sys.argv[2], exist_ok=True)
        for make in FIGURES:
            with open(os.path.join(sys.argv[2], f"{make.__name__}.jsx"), "w", encoding="utf-8") as handle:
                handle.write(make().jsx())
        return
    for make in FIGURES:
        with open(os.path.join(here, "img", f"{make.__name__}.svg"), "w", encoding="utf-8") as handle:
            handle.write(make().svg())
    os.makedirs(os.path.join(here, "en", "img"), exist_ok=True)
    for make in ENGLISH:
        with open(os.path.join(here, "en", "img", f"{make.__name__}.svg"), "w", encoding="utf-8") as handle:
            handle.write(english(make).svg())


if __name__ == "__main__":
    main()
